"""Fill the MLflow dashboards in runs/mlflow/: one per training run, its logged curves, settings and benchmark scores."""

import hashlib
import json
import logging
import re
import sys
import tarfile
import time
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path

import pandas as pd
from mlflow.entities import (
    Dataset,
    DatasetInput,
    InputTag,
    LoggedModelOutput,
    LoggedModelStatus,
    Metric,
    Param,
    Run,
    RunTag,
)
from mlflow.tracking import MlflowClient
from mlflow.utils.mlflow_tags import MLFLOW_MODEL_IS_EXTERNAL
from pydantic import BaseModel, ConfigDict, JsonValue

import audit_dpo.config
import audit_dpo.log
from audit_dpo import huggingface, pins
from audit_dpo.train import host

logger = logging.getLogger(__name__)

LOG, VAL, MANIFEST = "train_log.jsonl", "val_metrics.json", "manifest.json"  # a run's logs, under run/ on the Hub
BATCH = 1000  # the most metrics MLflow takes in one call


class Source(BaseModel):
    """One training run's logs as found: in its pinned model repo, or in a copy of the GPU host's outputs."""

    model_config = ConfigDict(frozen=True)
    model: str
    arm: str
    seed: int
    logs: dict[str, str]  # LOG, VAL and MANIFEST, those written so far, by name
    written: float = 0  # when the host last wrote them, in seconds since 1970, for a run in a copy
    repo: str = ""
    revision: str = ""

    @property
    def key(self) -> str:
        """Return the run's folder under runs/, which names its dashboard."""
        return f"{self.model}/{self.arm}/seed{self.seed}"


def folder() -> Path:
    """Return the dashboards' folder, runs/mlflow/, which make train-dashboard-ui serves: an SQLite store and run files."""
    return audit_dpo.config.RUNS_DIR / "mlflow"


def client() -> MlflowClient:
    """Return a client of the dashboards' store, made if new, with MLflow's empty Default experiment hidden."""
    folder().mkdir(parents=True, exist_ok=True)
    dashboards = MlflowClient(tracking_uri=f"sqlite:///{(folder() / 'mlflow.db').as_posix()}")
    if dashboards.get_experiment("0").lifecycle_stage == "active":
        dashboards.delete_experiment("0")
    return dashboards


def published(model: str, arm: str, repo: str, revision: str) -> Source:
    """Return a published run's logs, from its model repo at its pinned commit."""
    logs = {name: huggingface.model_file(repo, f"run/{name}", revision) for name in (LOG, VAL, MANIFEST)}
    seed = int(json.loads(logs[MANIFEST])["seed"])
    return Source(model=model, arm=arm, seed=seed, logs=logs, repo=repo, revision=revision)


def commits(model: str) -> dict[str, tuple[str, str]]:
    """Return the model's pinned runs, arm -> (repo, commit): its SFT run, once pinned, and each DPO run in pins.json."""
    gpu = host.gpu_settings(model)
    found = {"sft": (gpu.SFT_MODEL_REPO, gpu.SFT_MODEL_REVISION)} if gpu.SFT_MODEL_REPO else {}
    dpo = {arm: commit for arm, commit in pins.read().checkpoints.get(model, {}).items() if arm in gpu.MODEL_NAMES}
    return found | {arm: (f"{gpu.HF_ORG}/{model}-{gpu.MODEL_NAMES[arm]}", commit) for arm, commit in dpo.items()}


def pinned(model: str) -> list[Source]:
    """Return the model's SFT run and each DPO run pinned in pins.json, with their published logs."""
    return [published(model, arm, repo, revision) for arm, (repo, revision) in commits(model).items()]


def copied(archive: Path) -> list[Source]:
    """Return the runs not pinned yet whose logs are in a copy of a host's outputs, out/<model>/<arm>/seed<seed>/."""
    done = {(model, arm) for model in audit_dpo.config.TRAINED_MODELS for arm in commits(model)}
    runs: dict[tuple[str, str, int], dict[str, str]] = {}
    written: dict[tuple[str, str, int], float] = {}
    with tarfile.open(archive) as tar:
        for member in tar.getmembers():
            found = re.fullmatch(r"out/([^/]+)/([^/]+)/seed(\d+)/([^/]+)", member.name)  # not out/_smoke/'s
            if found and member.isfile() and found[4] in (LOG, VAL, MANIFEST) and found.group(1, 2) not in done:
                run = (found[1], found[2], int(found[3]))
                runs.setdefault(run, {})[found[4]] = tar.extractfile(member).read().decode("utf-8")
                written[run] = max(written.get(run, 0), member.mtime)
    return [
        Source(model=model, arm=arm, seed=seed, logs=logs, written=written[model, arm, seed])
        for (model, arm, seed), logs in sorted(runs.items())
        if model in audit_dpo.config.MODEL_NAMES and arm in audit_dpo.config.ARM_NAMES
    ]


def whole_lines(source: Source) -> list[str]:
    """Return a train_log's whole lines; a copy taken while the host writes it may end in part of one."""
    return [line for line in source.logs.get(LOG, "").split("\n")[:-1] if line.strip()]


def digest(lines: list[str]) -> str:
    """Return the SHA-256 of log lines, which tells a log that grew from one that began again."""
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def numbers(values: dict[str, JsonValue]) -> dict[str, float]:
    """Return the numeric values of a log line or a summary, leaving out flags and lists."""
    return {k: float(v) for k, v in values.items() if isinstance(v, int | float) and not isinstance(v, bool)}


def line_metrics(line: dict[str, JsonValue], start: int) -> list[Metric]:
    """Return a train_log line as metrics at its step, timed by the minutes the run had taken."""
    values = numbers(line)
    step = int(values.pop("step", 0))
    at = start + int(values.get("perf/elapsed_min", 0) * 60_000)
    return [Metric(key, value, at, step) for key, value in values.items()]


def score_metrics(scores: pd.DataFrame, source: Source, at: int) -> list[Metric]:
    """Return the run's benchmark scores from results/eval_benchmarks.csv as <judge>/<score> metrics, logged at."""
    rows = scores[(scores.model == source.model) & (scores.arm == source.arm) & (scores.seed == source.seed)]
    columns = [column for column in rows.select_dtypes("number").columns if column != "seed"]
    long = rows.melt(id_vars="judge", value_vars=columns).dropna()
    return [Metric(f"{judge}/{name}", float(value), at, 0) for judge, name, value in long.itertuples(index=False)]


def flat(manifest: dict[str, JsonValue]) -> dict[str, str]:
    """Return a manifest's settings as params, package versions as packages.<name>; lists stay in its file."""
    params = {k: v for k, v in manifest.items() if not isinstance(v, dict | list)}
    params |= {f"{k}.{name}": v for k, sub in manifest.items() if isinstance(sub, dict) for name, v in sub.items()}
    return {k: str(v) for k, v in params.items()}


def started(source: Source) -> int:
    """Return when the run began, in ms: its manifest's time less its length, or its copy's time less its log's."""
    if MANIFEST in source.logs:
        manifest = json.loads(source.logs[MANIFEST])
        end = datetime.fromisoformat(manifest["created_utc"]).timestamp()
        return int((end - float(manifest.get("elapsed_s", 0))) * 1000)
    minutes = [numbers(json.loads(line)).get("perf/elapsed_min", 0) for line in whole_lines(source)]
    return int((source.written - 60 * max(minutes, default=0)) * 1000)


def run_tags(source: Source) -> dict[str, str]:
    """Return the tags that find a run's dashboard, and its training script, which the Source column shows."""
    script = "sft.py" if source.arm == "sft" else "dpo.py"
    tags = {"run": source.key, "model": source.model, "arm": source.arm, "seed": str(source.seed)}
    return tags | {"mlflow.source.name": script, "mlflow.source.type": "JOB"}


def link(dashboards: MlflowClient, run: Run, source: Source) -> None:
    """Link a published run to its checkpoint on the Hub: a note, and an MLflow model, which the Models column shows."""
    url = f"https://huggingface.co/{source.repo}/tree/{source.revision}"
    tags = {"repo": source.repo, "revision": source.revision}
    name = source.repo.split("/")[1].removeprefix(f"{source.model}-")  # MLflow refuses the "." in the model's size
    external = tags | {"url": url, MLFLOW_MODEL_IS_EXTERNAL: "true"}
    model = dashboards.create_logged_model(run.info.experiment_id, name, run.info.run_id, external)
    dashboards.finalize_logged_model(model.model_id, LoggedModelStatus.READY)
    dashboards.log_outputs(run.info.run_id, [LoggedModelOutput(model.model_id, 0)])
    tags |= {"mlflow.note.content": f"Checkpoint: {url}"}
    dashboards.log_batch(run.info.run_id, tags=[RunTag(k, v) for k, v in tags.items()])  # last: its revision marks it


def experiment(dashboards: MlflowClient, model: str) -> str:
    """Return the id of the model's experiment, named as the figures name the model."""
    name = audit_dpo.config.MODEL_NAMES[model][0]
    if found := dashboards.get_experiment_by_name(name):
        return found.experiment_id
    return dashboards.create_experiment(name, artifact_location=(folder() / "artifacts" / model).as_uri())


def stale(run: Run, source: Source, lines: list[str]) -> bool:
    """Say whether a dashboard no longer matches its run: another pinned commit, a log begun otherwise, or no model."""
    tags = run.data.tags
    retrained = source.revision and tags.get("revision", source.revision) != source.revision
    older = "revision" in tags and not (run.outputs and run.outputs.model_outputs)  # made before link() logged models
    return bool(retrained) or older or digest(lines[: int(tags.get("lines", "0"))]) != tags.get("log_sha", digest([]))


def dashboard(dashboards: MlflowClient, source: Source, lines: list[str]) -> Run:
    """Return the run's MLflow run, made if new, and made again if it no longer matches the run's commit or log."""
    experiment_id = experiment(dashboards, source.model)
    found = dashboards.search_runs([experiment_id], f"tags.run = '{source.key}'", max_results=1)
    if found and stale(found[0], source, lines):  # retrained, or begun again on another host
        for output in found[0].outputs.model_outputs:
            dashboards.delete_logged_model(output.model_id)
        dashboards.delete_run(found[0].info.run_id)
        found = []
    if not found:
        name = f"{audit_dpo.config.MODEL_NAMES[source.model][1]} {audit_dpo.config.ARM_NAMES[source.arm]}"
        found = [dashboards.create_run(experiment_id, started(source), run_tags(source), run_name=name)]
    if source.revision and "revision" not in found[0].data.tags:  # new, or a host copy's run now published
        link(dashboards, found[0], source)
    return found[0]


def send(dashboards: MlflowClient, run_id: str, metrics: list[Metric], params: list[Param] | None = None) -> None:
    """Log metrics, 1,000 a call, and params, 100 a call, as MLflow takes them."""
    for i in range(0, len(metrics), BATCH):
        dashboards.log_batch(run_id, metrics=metrics[i : i + BATCH])
    params = params or []
    for i in range(0, len(params), 100):
        dashboards.log_batch(run_id, params=params[i : i + 100])


def training_set(manifest: dict[str, JsonValue]) -> DatasetInput:
    """Return the Hub dataset a run trained on, which the Dataset column shows: SFT's, or its DPO method's subset."""
    if manifest["stage"] == "sft":
        repo, revision, subset = manifest["sft_dataset"], manifest["sft_dataset_revision"], None
    else:
        repo, revision, subset = manifest["dataset_repo"], manifest["dataset_revision"], manifest["method"]
    source = json.dumps({"path": repo, "config_name": subset, "revision": revision})
    name, digest = str(subset or str(repo).split("/")[1]), str(revision)[:7]
    dataset = Dataset(name, digest, "hugging_face", source, profile=json.dumps({"num_rows": manifest["n_train"]}))
    return DatasetInput(dataset, [InputTag("mlflow.data.context", "training")])


def finish(dashboards: MlflowClient, run_id: str, source: Source, steps: int) -> None:
    """Log a finished run's settings, training set, final validation and log files; end it at its manifest's time."""
    manifest, validation = json.loads(source.logs[MANIFEST]), json.loads(source.logs.get(VAL, "{}"))
    end = int(datetime.fromisoformat(manifest["created_utc"]).timestamp() * 1000)
    params = [Param(key, value) for key, value in flat(manifest).items()]
    send(dashboards, run_id, [Metric(f"val/{k}", v, end, steps) for k, v in numbers(validation).items()], params)
    dashboards.log_inputs(run_id, [training_set(manifest)])
    for name, text in source.logs.items():
        dashboards.log_text(run_id, text, name)
    if validation.get("kl_by_length"):
        dashboards.log_table(run_id, pd.DataFrame(validation["kl_by_length"]), "kl_by_length.json")
    dashboards.set_tag(run_id, "complete", "true")
    dashboards.set_terminated(run_id, "FINISHED", end_time=end)


def record(dashboards: MlflowClient, source: Source, scores: pd.DataFrame, metaflow_run: str = "") -> int:
    """Bring a run's dashboard up to its logs and scores, only what is new; return its log lines."""
    lines = whole_lines(source)
    run = dashboard(dashboards, source, lines)
    run_id, start = run.info.run_id, run.info.start_time
    logged = [json.loads(line) for line in lines]
    new = logged[int(run.data.tags.get("lines", "0")) :]
    send(dashboards, run_id, [metric for line in new for metric in line_metrics(line, start)])
    dashboards.log_batch(run_id, tags=[RunTag("lines", str(len(lines))), RunTag("log_sha", digest(lines))])
    if MANIFEST in source.logs and run.data.tags.get("complete") != "true":
        finish(dashboards, run_id, source, max((int(numbers(line).get("step", 0)) for line in logged), default=0))
    latest, now = run.data.metrics, int(time.time() * 1000)  # the newest point is the one MLflow shows
    send(dashboards, run_id, [m for m in score_metrics(scores, source, now) if latest.get(m.key) != m.value])
    if metaflow_run:
        dashboards.set_tag(run_id, "metaflow_run", metaflow_run)
    return len(lines)


def scores() -> pd.DataFrame:
    """Return every run's benchmark scores by judge, results/eval_benchmarks.csv."""
    return pd.read_csv(audit_dpo.config.RESULTS / "eval_benchmarks.csv")


def live(archive: Path) -> None:
    """Add the new log lines in a fresh copy of a host's outputs to their runs' dashboards (make pipeline HOST=)."""
    dashboards, table = client(), scores()
    for source in copied(archive):
        logger.info("dashboard: %s at %s log lines", source.key, record(dashboards, source, table))


def main(models: Iterable[str] = audit_dpo.config.TRAINED_MODELS, metaflow_run: str = "") -> dict[str, int]:
    """Bring the dashboards up to each model's pinned runs and its runs in the hosts' copies; return their log lines."""
    models = tuple(models)
    dashboards, table = client(), scores()
    lines = {source.key: record(dashboards, source, table, metaflow_run) for m in models for source in pinned(m)}
    if empty := sorted(key for key, n in lines.items() if not n):
        raise SystemExit(f"dashboard: {empty} have no training log on the Hub; see their run/ folders")
    copies = [s for tar in (audit_dpo.config.RUNS_DIR / host.BACKUPS).glob("*.tar") for s in copied(tar)]
    newest = {s.key: s for s in sorted(copies, key=lambda s: s.written) if s.model in models}  # a run on two hosts
    lines |= {key: record(dashboards, source, table, metaflow_run) for key, source in newest.items()}
    logger.info("dashboard: %s runs in %s; make train-dashboard-ui serves them", len(lines), folder())
    return lines


if __name__ == "__main__":
    audit_dpo.log.setup()
    main(sys.argv[1:] or audit_dpo.config.TRAINED_MODELS)
