"""Tests of the MLflow dashboards: a run's logs fill its dashboard once, only what is new is added, a new pin replaces it."""

import io
import itertools
import json
import shutil
import tarfile
from types import SimpleNamespace

import pandas as pd
import pytest
from mlflow.tracking import MlflowClient

import audit_dpo.config
from audit_dpo import huggingface
from audit_dpo.train import dashboard, host

MANIFEST = {"created_utc": "2026-12-30T10:00:00+00:00", "elapsed_s": 600.0, "seed": 42, "beta": 0.01}
END = 1_798_624_800_000  # its created_utc in ms
WRITTEN = 1_798_624_000  # when the host last wrote a run's logs, in seconds

pytestmark = pytest.mark.filterwarnings("ignore::sqlalchemy.exc.SADeprecationWarning")  # MLflow's own store
MANIFEST |= {"packages": {"trl": "0.24.0"}, "installed": ["trl==0.24.0"]}
VAL = {"mean_dpo_loss": 0.6, "n_pairs": 2000, "kl_by_length": [{"bin": 1, "kl": 0.1}], "eval_curve": [{"step": 5}]}


def scores(lc):
    """Return a benchmark table with one judge's scores for the 0.6B Confirmed DPO run."""
    row = {"model": "qwen3-0.6b", "arm": "confirmed_dpo", "seed": 42, "judge": "gpt-4o", "ae_lc_win_rate": lc}
    return pd.DataFrame([row | {"mt_average": None, "complete": True}])


def log(lines, partial=False):
    """Return a train_log with the given number of lines, and part of one more if partial."""
    rows = [
        {"step": 5 * i, "loss": round(0.7 - i / 100, 2), "perf/elapsed_min": i, "opt/grad_clipped": False}
        for i in range(lines)
    ]
    return "".join(json.dumps(row) + "\n" for row in rows) + ('{"step": 99, "lo' if partial else "")


def source(lines, finished=False, revision="", partial=False, arm="confirmed_dpo"):
    """Return a 0.6B run's logs so far, published at revision if one is given."""
    logs = {dashboard.LOG: log(lines, partial)}
    logs |= {dashboard.MANIFEST: json.dumps(MANIFEST), dashboard.VAL: json.dumps(VAL)} if finished else {}
    repo = f"auditdpo/qwen3-0.6b-{arm.replace('_', '-')}" if revision else ""
    return dashboard.Source(
        model="qwen3-0.6b", arm=arm, seed=42, logs=logs, written=WRITTEN, repo=repo, revision=revision
    )


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    """Return an empty store's database, its tables made once for the module."""
    path = tmp_path_factory.mktemp("store") / "mlflow.db"
    MlflowClient(tracking_uri=f"sqlite:///{path.as_posix()}").search_experiments()
    return path


@pytest.fixture
def store(tmp_path, monkeypatch, tables):
    """Return a client of an empty store under a temporary runs/, the dashboards' clock a second on at each look."""
    monkeypatch.setattr(audit_dpo.config, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(dashboard, "time", SimpleNamespace(time=itertools.count(WRITTEN + 60).__next__))
    dashboard.folder().mkdir(parents=True)
    shutil.copy(tables, dashboard.folder() / "mlflow.db")
    return dashboard.client()


def runs(store):
    """Return the 0.6B experiment's runs."""
    return store.search_runs([store.get_experiment_by_name("Qwen3-0.6B").experiment_id])


def points(store, run, key):
    """Return a metric's logged values."""
    return [m.value for m in store.get_metric_history(run.info.run_id, key)]


def test_a_run_gains_only_its_new_whole_lines_then_its_settings_once_it_ends_and_its_changed_scores(store):
    assert dashboard.record(store, source(3, partial=True), scores(5.0)) == 3
    [run] = runs(store)
    assert run.info.run_name == "Confirmed DPO" and run.info.status == "RUNNING" and not run.data.params
    assert run.info.start_time == (WRITTEN - 120) * 1000  # its log was 2 minutes in when the host last wrote it
    assert points(store, run, "loss") == [0.7, 0.69, 0.68] and "opt/grad_clipped" not in run.data.metrics
    assert run.data.metrics == {"loss": 0.68, "perf/elapsed_min": 2.0, "gpt-4o/ae_lc_win_rate": 5.0}
    assert dashboard.record(store, source(5, finished=True), scores(5.0)) == 5
    [run] = runs(store)
    assert points(store, run, "loss") == [0.7, 0.69, 0.68, 0.67, 0.66] and run.info.status == "FINISHED"
    assert run.data.params == {"created_utc": MANIFEST["created_utc"], "elapsed_s": "600.0", "seed": "42"} | {
        "beta": "0.01",
        "packages.trl": "0.24.0",
    }
    assert run.data.metrics["val/mean_dpo_loss"] == 0.6 and run.data.tags["complete"] == "true"
    assert run.info.end_time == END
    files = {f.path for f in store.list_artifacts(run.info.run_id)}
    assert files == {"train_log.jsonl", "manifest.json", "val_metrics.json", "kl_by_length.json"}
    for lc in (6.0, 5.0, 5.0):  # a score that falls is the one shown, logged once
        dashboard.record(store, source(5, finished=True), scores(lc))
    [run] = runs(store)
    assert points(store, run, "gpt-4o/ae_lc_win_rate") == [5.0, 6.0, 5.0] and len(points(store, run, "loss")) == 5
    assert run.data.metrics["gpt-4o/ae_lc_win_rate"] == 5.0


def test_a_log_that_began_again_on_another_host_gets_a_new_dashboard_that_then_grows(store):
    dashboard.record(store, source(4), scores(5.0))
    [first] = runs(store)
    dashboard.record(store, source(2), scores(5.0))
    [again] = runs(store)
    assert again.info.run_id != first.info.run_id and points(store, again, "loss") == [0.7, 0.69]
    dashboard.record(store, source(3), scores(5.0))
    [same] = runs(store)
    assert same.info.run_id == again.info.run_id and points(store, same, "loss") == [0.7, 0.69, 0.68]


def test_a_host_copy_s_run_keeps_its_dashboard_once_published_and_a_new_pinned_commit_replaces_it(store):
    dashboard.record(store, source(2), scores(5.0))
    [first] = runs(store)
    dashboard.record(store, source(4, finished=True, revision="a" * 40), scores(5.0))
    [same] = runs(store)
    assert same.info.run_id == first.info.run_id and same.data.tags["revision"] == "a" * 40
    assert "huggingface.co/auditdpo/qwen3-0.6b-confirmed-dpo/tree/" in same.data.tags["mlflow.note.content"]
    dashboard.record(store, source(4, finished=True, revision="b" * 40), scores(5.0))
    [new] = runs(store)
    assert new.info.run_id != first.info.run_id and new.data.tags["revision"] == "b" * 40
    assert len(points(store, new, "loss")) == 4


def tar(files, mtime=WRITTEN):
    """Return a tar of {path: text}, each written at mtime."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name, text in files.items():
            info = tarfile.TarInfo(name)
            info.size, info.mtime = len(text.encode()), mtime
            archive.addfile(info, io.BytesIO(text.encode()))
    return buffer.getvalue()


def test_a_host_copy_gives_its_runs_not_pinned_yet_and_main_adds_them(store, tmp_path, monkeypatch):
    run = "out/qwen3-0.6b/confirmed_dpo/seed42/"
    files = {
        run + "train_log.jsonl": log(2),
        run + "manifest.json": json.dumps(MANIFEST),
        run + "generations.jsonl": "{}\n",
    }
    files |= {"out/qwen3-0.6b/full_dpo/seed42/train_log.jsonl": log(1), "out/qwen3-0.6b/sft/seed42/manifest.json": ""}
    files |= {
        "out/qwen3-0.6b/ref_cache/seed42/train_log.jsonl": "",
        "out/run.log": "",
        "out/qwen3-0.6b/manifest.json": "",
    }
    files |= {"out/_smoke/qwen3-0.6b/rand50_dpo/seed42/train_log.jsonl": log(1)}  # the smoke test's, not a run
    archive = audit_dpo.config.RUNS_DIR / host.BACKUPS / "qwen3-0.6b_root_203.0.113.7_18588.tar"
    archive.parent.mkdir(parents=True)
    archive.write_bytes(tar(files))
    older = archive.with_name("qwen3-0.6b_root_198.51.100.1_22.tar")  # a host lost before the run moved on
    older.write_bytes(tar({run + "train_log.jsonl": log(1)}, mtime=WRITTEN - 3600))
    [found] = dashboard.copied(archive)
    assert found.key == "qwen3-0.6b/confirmed_dpo/seed42" and set(found.logs) == {"train_log.jsonl", "manifest.json"}
    assert found.written == WRITTEN
    monkeypatch.setattr(dashboard, "pinned", lambda model: [source(3, finished=True, revision="a" * 40, arm="sft")])
    monkeypatch.setattr(dashboard, "scores", lambda: scores(5.0))
    assert dashboard.main(("qwen3-0.6b",)) == {"qwen3-0.6b/sft/seed42": 3, "qwen3-0.6b/confirmed_dpo/seed42": 2}
    [sft] = [run for run in runs(store) if run.data.tags["arm"] == "sft"]
    assert sft.info.start_time == END - 600_000 and sft.data.tags["repo"] == "auditdpo/qwen3-0.6b-sft"


def test_a_pinned_run_without_a_training_log_stops_the_dashboards(store, monkeypatch):
    monkeypatch.setattr(dashboard, "pinned", lambda model: [source(0, finished=True, revision="a" * 40, arm="sft")])
    with pytest.raises(SystemExit, match=r"\['qwen3-0.6b/sft/seed42'\] have no training log"):
        dashboard.main(("qwen3-0.6b",))


def test_each_pinned_run_s_logs_come_from_its_model_repo_at_its_commit(monkeypatch):
    asked = []

    def model_file(repo, path, revision):
        asked.append((repo, path, revision))
        return json.dumps(MANIFEST) if path.endswith("manifest.json") else "{}"

    monkeypatch.setattr(huggingface, "model_file", model_file)
    found = dashboard.pinned("qwen3-0.6b")
    assert [s.arm for s in found] == ["sft", *audit_dpo.config.METHODS]
    assert found[0].repo == "auditdpo/qwen3-0.6b-sft" and found[6].repo == "auditdpo/qwen3-0.6b-easy-len-50-dpo"
    assert ("auditdpo/qwen3-0.6b-full-dpo", "run/train_log.jsonl", found[1].revision) in asked
    assert len(asked) == 3 * len(found) and all(s.seed == 42 for s in found)
