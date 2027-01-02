"""Tests of state.py: what it reads from runs/, and each model's next step in order: train, judge, pin, publish."""

import json

import pytest

import audit_dpo.config
from audit_dpo.eval import config, jobs, publish, state

GPU = "NVIDIA A100-SXM4-80GB"  # the 0.6B runs' GPU, as train/gpu/config.py names it


def found(**changes):
    """Return a 0.6B state with nothing left, changed as given."""
    done = {"model": "qwen3-0.6b", "missing": [], "owed": {"gpt-6-luna": 0}, "arena_hard": []}
    return state.State(**done | {"unpinned": [], "unpublished": []} | changes)


def test_runs_with_no_replies_are_trained_first_on_the_model_s_gpu_with_the_judges_paid_after():
    step = state.next_step(found(missing=["confirmed_dpo", "confirmedflipped_dpo"], owed={"gpt-6-luna": 9}), [])
    assert step == (
        f"rent a host with one {GPU}, then make pipeline MODEL=qwen3-0.6b HOST=root@<address>:<port> "
        'CONFIG=qwen3-0.6b METHODS="confirmed_dpo confirmedflipped_dpo" PAY=True'
    )
    every = state.next_step(found(missing=list(audit_dpo.config.MODEL_ARMS["qwen3-0.6b"])), [])
    assert "METHODS" not in every and every.endswith("CONFIG=qwen3-0.6b PAY=True")


def test_a_model_whose_runs_are_published_but_not_answered_is_answered_on_a_gpu_of_more_than_80_gb(monkeypatch):
    arms = list(audit_dpo.config.MODEL_ARMS["qwen3-8b"])
    host = "HOST=root@<address>:<port>"
    pins = audit_dpo.config.Pins(eval=audit_dpo.config.PINS.eval, checkpoints={})
    monkeypatch.setattr(audit_dpo.config, "PINS", pins)
    train = f"rent a host with one NVIDIA B200, then make pipeline MODEL=qwen3-8b {host} CONFIG=qwen3-8b"  # no replies
    assert state.next_step(found(model="qwen3-8b", missing=arms), []) == train
    pins = audit_dpo.config.Pins(eval=pins.eval, checkpoints={"qwen3-8b": dict.fromkeys(arms, "c" * 40)})
    monkeypatch.setattr(audit_dpo.config, "PINS", pins)
    answer = (
        f"rent a host with one GPU of more than 80 GB, then make pipeline MODEL=qwen3-8b {host} CONFIG=qwen3-8b-replies"
    )
    assert state.next_step(found(model="qwen3-8b", missing=arms), []) == f"{answer} PAY=True"


@pytest.mark.parametrize(
    "changes,step",
    [
        (
            {"owed": {"gpt-6-luna": 3}, "unpinned": ["r"], "unpublished": ["f"]},
            "make pipeline MODEL=qwen3-0.6b PAY=True",
        ),
        ({"unpinned": ["r"], "unpublished": ["f"]}, "make pipeline MODEL=qwen3-0.6b, which pins"),
        ({"unpublished": ["f"]}, "make pipeline MODEL=qwen3-0.6b PUBLISH=True"),
        ({}, "nothing left"),
    ],
)
def test_the_judges_are_paid_then_the_checkpoints_pinned_then_runs_published(changes, step):
    assert state.next_step(found(**changes), []).startswith(step)


def test_arena_hard_replies_wait_for_their_turn_then_for_the_team_s_decision(monkeypatch):
    monkeypatch.setattr(config, "ARENA_HARD_MODELS", ("qwen3-1.7b",))  # off for this model
    replies = found(arena_hard=["qwen3-0.6b/sft/seed42"])
    assert state.next_step(replies, ["qwen3-1.7b/sft/seed42 has no replies"]).startswith("none for now")
    decision = state.next_step(replies, [])
    assert decision.startswith("the team's decision: add qwen3-0.6b to ARENA_HARD_MODELS")
    assert decision.endswith("make pipeline MODEL=qwen3-0.6b PAY=True")
    monkeypatch.setattr(config, "ARENA_HARD_MODELS", ("qwen3-0.6b",))  # on: its calls are owed like any other
    assert state.next_step(replies, []) == "nothing left"


def test_only_a_dpo_run_that_answered_with_a_checkpoint_not_pinned_is_listed():
    pinned = audit_dpo.config.PINS.checkpoints["qwen3-0.6b"]["full_dpo"]
    summaries = {
        "qwen3-0.6b/sft/seed42": [{"revision": "a" * 40}],  # the SFT checkpoint is pinned in train/gpu/config.py
        "qwen3-0.6b/full_dpo/seed42": [{"revision": pinned}],
        "qwen3-0.6b/audit_dpo/seed42": [{"revision": pinned}],
        "qwen3-0.6b/confirmed_dpo/seed42": [{"revision": "b" * 40}],
        "qwen3-0.6b/rand50_dpo/seed42": [],
    }
    assert state.unpinned("qwen3-0.6b", summaries) == ["qwen3-0.6b/audit_dpo/seed42", "qwen3-0.6b/confirmed_dpo/seed42"]


@pytest.mark.parametrize(
    "path,model",
    [
        ("qwen3-1.7b/full_dpo/seed42/generations.jsonl", "qwen3-1.7b"),
        ("eval/gpt-6-luna/qwen3-0.6b_sft_seed42.jsonl", "qwen3-0.6b"),
    ],
)
def test_a_file_belongs_to_the_model_of_its_folder_or_its_log_s_name(path, model):
    assert state.model_of(path) == model


def test_a_file_the_pinned_revision_lacks_or_holds_less_of_is_not_published(monkeypatch, tmp_path):
    monkeypatch.setattr(audit_dpo.config, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(audit_dpo.config, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(config, "EVAL", tmp_path / "runs" / "eval")
    pinned = audit_dpo.config.REVISIONS[publish.REPO].folder
    files = {
        "qwen3-0.6b/sft/seed42/generations.jsonl": ("a\n", "a\n"),
        "qwen3-0.6b/sft/seed42/gen_summary.json": ("{}\n", None),
        "eval/gpt-6-luna/qwen3-0.6b_sft_seed42.jsonl": ("x\ny\n", "x\n"),
    }
    for name, (ours, published) in files.items():
        (tmp_path / "runs" / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "runs" / name).write_text(ours)
        if published is not None:
            (pinned / name).parent.mkdir(parents=True, exist_ok=True)
            (pinned / name).write_text(published)
    assert state.unpublished(["qwen3-0.6b/sft/seed42"]) == list(files)[1:]


def test_the_report_reads_each_run_s_summaries_and_names_each_model_s_next_step(monkeypatch, tmp_path, logs):
    monkeypatch.setattr(audit_dpo.config, "RUNS_DIR", tmp_path)
    summary = tmp_path / "qwen3-0.6b" / "sft" / "seed42" / "gen_summary_arena_hard.json"
    summary.parent.mkdir(parents=True)
    summary.write_text(json.dumps({"revision": None, "benchmarks": ["arena_hard"]}))
    monkeypatch.setattr(jobs, "check_extends_pinned", lambda root: None)
    monkeypatch.setattr(jobs, "pulled", lambda root: {"qwen3-0.6b/sft/seed42": {}})
    monkeypatch.setattr(jobs, "jobs", lambda generations: [])
    monkeypatch.setattr(state, "unpublished", lambda runs: [])
    steps = state.main(("qwen3-0.6b",))
    assert list(steps) == ["qwen3-0.6b"] and steps["qwen3-0.6b"].startswith(f"rent a host with one {GPU}")
    out = "\n".join(logs())
    assert "qwen3-0.6b replies: 1 of 9 runs; none for full_dpo" in out
    assert "qwen3-0.6b Arena-Hard-Auto: on, answered by 1 of 9 runs" in out
    with pytest.raises(SystemExit, match="no model"):
        state.main(("qwen3-4b",))
