"""Run the study for one model as a Metaflow flow: inputs, GPU runs, judging, scores, analyses, upload, dashboards."""

import hashlib
import logging
import subprocess

from metaflow import FlowSpec, Parameter, current, step

import audit_dpo.analysis.agreement
import audit_dpo.analysis.comparison
import audit_dpo.analysis.composition
import audit_dpo.analysis.direction
import audit_dpo.analysis.readings
import audit_dpo.config
import audit_dpo.eval.jobs
import audit_dpo.eval.judge
import audit_dpo.eval.publish
import audit_dpo.eval.pull
import audit_dpo.eval.score
import audit_dpo.eval.state
import audit_dpo.figures.audit
import audit_dpo.figures.difficulty_map
import audit_dpo.figures.docs_tables
import audit_dpo.figures.engineering
import audit_dpo.figures.eval_table
import audit_dpo.figures.length
import audit_dpo.figures.overview
import audit_dpo.figures.rank_agreement
import audit_dpo.huggingface
import audit_dpo.log
import audit_dpo.pins
import audit_dpo.train.bundle
import audit_dpo.train.host

logger = logging.getLogger(__name__)


def check(model: str, host: str, gpu_config: str, methods: str) -> None:
    """Stop unless the model is known, a host comes with one of its configurations, and the methods are new ones."""
    if model not in audit_dpo.config.MODEL_ARMS:
        raise SystemExit(f"pipeline: no model {model}; name one of {', '.join(audit_dpo.config.MODEL_ARMS)}")
    if bool(host) != bool(gpu_config) or (methods and not host):
        raise SystemExit("pipeline: give --host and --gpu-config together, and --methods only with them")
    if gpu_config and not gpu_config.startswith(model):  # else the flow trains one model and judges another
        raise SystemExit(f"pipeline: --gpu-config {gpu_config} is not one of {model}'s; give --model")
    if gpu_config:
        audit_dpo.train.host.gpu_settings(gpu_config)  # stops on a name train/gpu/config.py does not define
    trained = [arm for arm in audit_dpo.config.MODEL_ARMS[model] if arm in audit_dpo.config.TRAINING_SETS]
    if unknown := sorted(set(methods.split()) - set(trained)):
        raise SystemExit(f"pipeline: {unknown} are not {model}'s DPO methods: {', '.join(trained)}")
    if published := sorted(set(methods.split()) & set(audit_dpo.config.PINS.checkpoints.get(model, {}))):
        raise SystemExit(
            f"pipeline: {model}'s {published} are published ({audit_dpo.config.PINS_FILE.name}); name new ones"
        )


def summary_files(model: str) -> list[str]:
    """Return the model's generation summaries under runs/, by their path there."""
    root = audit_dpo.config.RUNS_DIR
    return [path.relative_to(root).as_posix() for path in sorted(root.glob(f"{model}/*/seed*/gen_summary*.json"))]


def check_collected(model: str, methods: str, collected: list[str]) -> None:
    """Stop unless every reply file the host gave has all its items and each method named has its replies."""
    root = audit_dpo.config.RUNS_DIR
    for name in collected:
        if name.endswith("/generations.jsonl"):
            audit_dpo.eval.jobs.read_generations(root / name)  # stops on a benchmark that lacks items
    seeds = audit_dpo.config.SEEDS
    paths = {
        f"{m}/seed{s}": audit_dpo.eval.jobs.generations_path(root, model, m, s) for m in methods.split() for s in seeds
    }
    if lacking := [run for run, path in paths.items() if not path.exists()]:
        raise SystemExit(f"pipeline: the host's run left no replies for {lacking}; see out/run.log there")


def check_publishable(model: str, calls: dict[str, int]) -> None:
    """Stop unless every run of the model has its replies in runs/ and none of its calls is owed."""
    root, runs = audit_dpo.config.RUNS_DIR, audit_dpo.eval.jobs.expected_runs()
    missing = [
        run
        for run, parts in runs.items()
        if parts[0] == model and not audit_dpo.eval.jobs.generations_path(root, *parts).exists()
    ]
    if missing or calls["to_send"]:
        raise SystemExit(
            f"pipeline: {model} is published once every run has its replies and no call is owed; "
            f"without replies: {missing or 'none'}, calls owed: {calls['to_send']:,}"
        )


class StudyFlow(FlowSpec):
    """The study for one model; each step skips the work done, so a rerun generates and pays only for what is new."""

    model = Parameter(
        "model", default="qwen3-1.7b", help="the model whose runs are judged: qwen3-0.6b, qwen3-1.7b or qwen3-8b"
    )
    host = Parameter("host", default="", help="a GPU host, user@address:port, that runs --gpu-config first")
    gpu_config = Parameter("gpu-config", default="", help="the train/gpu/config.py configuration the host runs")
    methods = Parameter("methods", default="", help="the new methods the host trains, space-separated; default all")
    pay = Parameter("pay", default=False, type=bool, help="send the judge calls owed (paid); without it, count them")
    publish_runs = Parameter("publish", default=False, type=bool, help="publish runs/ and pin the eval revision")

    @step
    def start(self) -> None:
        """Check the parameters, and record the code's commit and whether it had changes not committed."""
        check(self.model, self.host, self.gpu_config, self.methods)
        git = ["git", "-C", str(audit_dpo.config.REPO_ROOT)]
        self.commit = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        self.changed = bool(subprocess.run([*git, "status", "--porcelain"], capture_output=True, text=True).stdout)
        self.next(self.data)

    @step
    def data(self) -> None:
        """Download the pinned inputs data/ lacks, and copy into runs/ the pinned runs' files it lacks or has only part of."""
        audit_dpo.huggingface.main()
        self.pulled = audit_dpo.eval.pull.main()
        self.next(self.gpu)

    @step
    def gpu(self) -> None:
        """Run --gpu-config on --host, its dashboards fed every 5 minutes, and copy its outputs into runs/, checked; pin."""
        self.collected = []
        if self.host:
            audit_dpo.train.bundle.main()
            from audit_dpo.train import dashboard  # here: MLflow loads slowly, and every step starts a new process

            methods = tuple(self.methods.split())
            self.collected = audit_dpo.train.host.main(self.host, self.gpu_config, methods, dashboard.live)
            check_collected(self.model, self.methods, self.collected)
        self.pinned = audit_dpo.pins.pin_checkpoints(audit_dpo.train.host.checkpoints(summary_files(self.model)))
        self.next(self.judge)

    @step
    def judge(self) -> None:
        """Send the model's judge calls owed if --pay is given, and log each run's; with --pay, stop if any is owed."""
        runs = audit_dpo.eval.judge.model_runs((self.model,))
        if self.pay:
            audit_dpo.eval.judge.send_all(runs)
        self.calls = audit_dpo.eval.judge.status(runs)
        if self.pay and self.calls["to_send"]:  # a judge stopped or failed: the scores would miss them
            raise SystemExit(f"pipeline: {self.calls['to_send']:,} calls are still owed; run it again to send them")
        self.next(self.score)

    @step
    def score(self) -> None:
        """Score every pulled run for each judge that judged it."""
        audit_dpo.eval.score.main()
        self.next(self.analysis)

    @step
    def analysis(self) -> None:
        """Compute the comparisons, readings, direction, agreement and composition tables."""
        audit_dpo.analysis.comparison.main()  # before the readings and the direction, which read its table
        audit_dpo.analysis.readings.main()
        audit_dpo.analysis.direction.main()
        audit_dpo.analysis.agreement.main()
        audit_dpo.analysis.composition.main()
        self.next(self.figures)

    @step
    def figures(self) -> None:
        """Draw the figures and fill docs/overview.md's result tables from the results files."""
        audit_dpo.figures.overview.main()
        audit_dpo.figures.engineering.main()
        audit_dpo.figures.difficulty_map.main()
        audit_dpo.figures.length.main()
        audit_dpo.figures.audit.main()
        audit_dpo.figures.eval_table.main()
        audit_dpo.figures.rank_agreement.main()
        audit_dpo.figures.docs_tables.main()
        self.next(self.publish)

    @step
    def publish(self) -> None:
        """With --publish, once the model's runs are judged, publish runs/, read the revision back and pin it."""
        self.revision = ""
        if self.publish_runs:
            check_publishable(self.model, self.calls)
            self.revision = audit_dpo.eval.publish.main()
        self.next(self.dashboard)

    @step
    def dashboard(self) -> None:
        """Bring the model's MLflow dashboards up to each pinned run's logs and scores, tagged with this run."""
        from audit_dpo.train import dashboard  # here, as in gpu

        self.dashboards = dashboard.main((self.model,), metaflow_run=current.run_id)
        self.next(self.end)

    @step
    def end(self) -> None:
        """Record each results file's SHA-256 with the run, and log where the model stands and its next step."""
        paths = sorted(p for p in audit_dpo.config.RESULTS.iterdir() if p.is_file() and not p.name.startswith("."))
        self.outputs = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        logger.info("pipeline: run %s at %s, calls %s", current.run_id, self.commit[:7], self.calls)
        self.next_step = audit_dpo.eval.state.main((self.model,))[self.model]


if __name__ == "__main__":
    audit_dpo.log.setup()
    StudyFlow()
