"""Run the study for one model as a Metaflow flow: inputs, GPU replies, judging, scores, analyses and figures."""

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
import audit_dpo.eval.judge
import audit_dpo.eval.pull
import audit_dpo.eval.score
import audit_dpo.figures.audit
import audit_dpo.figures.difficulty_map
import audit_dpo.figures.docs_tables
import audit_dpo.figures.eval_table
import audit_dpo.figures.length
import audit_dpo.figures.overview
import audit_dpo.figures.rank_agreement
import audit_dpo.huggingface
import audit_dpo.log
import audit_dpo.train.bundle
import audit_dpo.train.host

logger = logging.getLogger(__name__)


def check(model: str, host: str, gpu_config: str, methods: str) -> None:
    """Stop unless the model is known, and a host comes with a configuration of that model's and methods only with it."""
    if model not in audit_dpo.config.MODEL_ARMS:
        raise SystemExit(f"pipeline: no model {model}; name one of {', '.join(audit_dpo.config.MODEL_ARMS)}")
    if bool(host) != bool(gpu_config) or (methods and not host):
        raise SystemExit("pipeline: give --host and --gpu-config together, and --methods only with them")
    if gpu_config and not gpu_config.startswith(model):  # else the flow trains one model and judges another
        raise SystemExit(f"pipeline: --gpu-config {gpu_config} is not one of {model}'s; give --model")


class StudyFlow(FlowSpec):
    """The study for one model; each step skips the work done, so a rerun generates and pays only for what is new."""

    model = Parameter("model", default="qwen3-1.7b", help="the model whose runs are judged: qwen3-0.6b or qwen3-1.7b")
    host = Parameter("host", default="", help="a GPU host, user@address:port, that runs --gpu-config first")
    gpu_config = Parameter("gpu-config", default="", help="the train/gpu/config.py configuration the host runs")
    methods = Parameter("methods", default="", help="the new methods the host trains, space-separated; default all")
    pay = Parameter("pay", default=False, type=bool, help="send the judge calls owed (paid); without it, count them")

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
        """Run --gpu-config on --host and copy its outputs into runs/; with no host, judge the replies there."""
        self.collected = []
        if self.host:
            audit_dpo.train.bundle.main()
            self.collected = audit_dpo.train.host.main(self.host, self.gpu_config, tuple(self.methods.split()))
        self.next(self.judge)

    @step
    def judge(self) -> None:
        """Send the model's judge calls owed if --pay is given, and log each run's calls done and owed."""
        runs = audit_dpo.eval.judge.model_runs((self.model,))
        if self.pay:
            audit_dpo.eval.judge.send_all(runs)
        self.calls = audit_dpo.eval.judge.status(runs)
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
        audit_dpo.figures.difficulty_map.main()
        audit_dpo.figures.length.main()
        audit_dpo.figures.audit.main()
        audit_dpo.figures.eval_table.main()
        audit_dpo.figures.rank_agreement.main()
        audit_dpo.figures.docs_tables.main()
        self.next(self.end)

    @step
    def end(self) -> None:
        """Record each results file's SHA-256 with the run, so two runs' outputs can be compared."""
        paths = sorted(p for p in audit_dpo.config.RESULTS.iterdir() if p.is_file() and not p.name.startswith("."))
        self.outputs = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        logger.info("pipeline: run %s at %s, calls %s", current.run_id, self.commit[:7], self.calls)


if __name__ == "__main__":
    audit_dpo.log.setup()
    StudyFlow()
