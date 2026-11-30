"""Tests of publish.py on a fake runs/exp2 tree with a fake upload; conftest.py blocks the network."""

import json

import pytest

from audit_dpo import huggingface
from experiment_02_label_swap import config
from experiment_02_label_swap.eval import publish

COMMIT = "0123456789abcdef0123456789abcdef01234567"


def item(benchmark: str, i: int) -> str:
    """Return one answered benchmark item as generate.py writes it."""
    turns = 2 if benchmark == "mt_bench" else 1
    return json.dumps(
        {
            "benchmark": benchmark,
            "prompt_id": f"{benchmark}_{i}",
            "category": "c",
            "turns": ["Q"] * turns,
            "responses": ["A"] * turns,
            "finish_reasons": ["stop"] * turns,
        }
    )


GENERATIONS = "".join(
    item(name, i) + "\n"
    for name, n in {"alpaca_eval": 805, "mt_bench": 80, "arena_hard": 500}.items()
    for i in range(n)
)


@pytest.fixture
def runs(tmp_path, monkeypatch):
    """Point Experiment 2 at an empty runs/exp2 in tmp_path; return a function writing a file under it."""
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path / "exp2")
    monkeypatch.setattr(config, "EVAL", tmp_path / "exp2" / "eval")

    def write(path: str, text: str = "{}\n") -> None:
        (config.RUNS_DIR / path).parent.mkdir(parents=True, exist_ok=True)
        (config.RUNS_DIR / path).write_text(text, encoding="utf-8")

    return write


@pytest.fixture
def sent(monkeypatch):
    """Replace the upload with one that records each commit's repo and files."""
    commits = []
    monkeypatch.setattr(huggingface, "upload", lambda repo, files: commits.append((repo, files)) or COMMIT)
    return commits


def test_main_uploads_the_replies_the_losses_and_the_judge_logs_and_nothing_else(runs, sent, logs):
    attempt = json.dumps({"benchmark": "mt_bench", "prompt_id": "mt_81", "turn": 1, "request": "r", "status": "ok"})
    published = {
        "qwen3-0.6b/sft/seed42/generations.jsonl": GENERATIONS,
        "qwen3-0.6b/sft/seed42/gen_summary.json": '{"arm": "sft"}\n',
        "qwen3-1.7b/audit_dpo/seed42/generations.jsonl": GENERATIONS,
        "eval/gpt-4o/qwen3-0.6b_sft_seed42.jsonl": f"{attempt}\n{attempt}\n",
        "eval/deepseek-v3.1/smoke.jsonl": f"{attempt}\n",
        "qwen3-1.7b/full_dpo/seed42/pair_losses_train.parquet": "PAR1",
        "qwen3-1.7b/hardness_2fold/seed42/pair_losses_heldout.parquet": "PAR1",
    }
    left_out = [
        "qwen3-0.6b/sft/seed42/generations_done.json",
        "qwen3-1.7b/full_dpo/seed42/pair_losses_val.parquet",  # not read by the agreement
        "qwen3-1.7b/hardness_2fold/seed42/generations.jsonl",  # not an arm
        "qwen3-4b/sft/seed42/generations.jsonl",  # not a trained model
        "data/full_dpo.parquet",
        "eval/judgments_alpaca_eval.parquet",  # recomputed from the logs
        "eyeball/qwen3-1.7b-sft.json",
    ]
    for path, text in published.items():
        runs(path, text)
    for path in left_out:
        runs(path, GENERATIONS)
    publish.main()
    ((repo, files),) = sent
    assert repo == config.OUTPUTS_REPO == "label-swap"
    assert sorted(files) == sorted(["README.md", *published])
    assert all(files[path] == text.encode() for path, text in published.items())
    assert "| qwen3-0.6b/sft/seed42 | 2 | 0 |" in files["README.md"]
    assert "| qwen3-1.7b/audit_dpo/seed42 | 0 | 0 |" in files["README.md"]
    out = "\n".join(logs())
    assert f"published 7 files of 2 pulled runs to auditdpo/label-swap at commit {COMMIT}" in out
    assert f'pin revision="{COMMIT}" of auditdpo/label-swap' in out


def test_the_card_names_both_judges_and_every_kind_of_file(runs):
    card = publish.card([])
    assert card.startswith("---\nlicense: other\nconfigs:\n- config_name: replies\n")
    assert 'data_files: "eval/*/*.jsonl"' in card and "CC BY-NC 4.0" in card
    for name, pin in config.JUDGES.items():
        assert f"`{name}` ({pin['model']})" in card and f"{name} attempts" in card
    for word in ("generations.jsonl", "gen_summary.json", "smoke.jsonl"):
        assert word in card


def test_judge_logs_alone_are_published(runs, sent):
    runs("eval/gpt-4o/smoke.jsonl")
    publish.main()
    assert sorted(sent[0][1]) == ["README.md", "eval/gpt-4o/smoke.jsonl"]


def test_nothing_to_publish_stops_before_any_upload(runs, sent):
    runs("data/full_dpo.parquet")
    with pytest.raises(SystemExit, match="no pulled replies or judge logs"):
        publish.main()
    assert sent == []


def test_a_run_whose_replies_lack_items_stops_before_any_upload(runs, sent):
    runs("qwen3-0.6b/sft/seed42/generations.jsonl", GENERATIONS.split("\n", 1)[1])
    with pytest.raises(SystemExit, match="lacks items"):
        publish.main()
    assert sent == []


def test_a_judge_log_with_the_account_id_stops_before_any_upload(runs, sent):
    runs("eval/gpt-4o/smoke.jsonl", json.dumps({"error": json.dumps({"user_id": "user_2abc"})}) + "\n")
    with pytest.raises(SystemExit, match="account user id"):
        publish.main()
    assert sent == []
    publish.check_no_account_id({"log": b'{"error": "{\\"user_id\\":\\"[removed]\\"}"}'})  # clip()'s mark
