"""Tests of publish.py on a fake runs/ tree with a fake upload; conftest.py blocks the network."""

import json

import pytest

import audit_dpo.config
from audit_dpo import huggingface, pins
from audit_dpo.eval import config, publish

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
    """Point the eval at an empty runs/ and pinned data in tmp_path; return a function writing a file under runs/."""
    monkeypatch.setattr(audit_dpo.config, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(audit_dpo.config, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(config, "EVAL", tmp_path / "runs" / "eval")
    audit_dpo.config.REVISIONS[publish.REPO].folder.mkdir(parents=True)  # a pinned eval revision with no run in it

    def write(path: str, text: str = "{}\n") -> None:
        (audit_dpo.config.RUNS_DIR / path).parent.mkdir(parents=True, exist_ok=True)
        (audit_dpo.config.RUNS_DIR / path).write_text(text, encoding="utf-8", newline="\n")

    return write


@pytest.fixture
def sent(monkeypatch):
    """Record each upload's repo, files, deleted folders and parent; a download gives back the last upload's files."""
    commits = []
    monkeypatch.setattr(
        huggingface,
        "upload",
        lambda repo, files, delete, parent: commits.append((repo, files, delete, parent)) or COMMIT,
    )

    def download(pin):
        for path, data in commits[-1][1].items():
            (pin.folder / path).parent.mkdir(parents=True, exist_ok=True)
            (pin.folder / path).write_bytes(data.encode() if isinstance(data, str) else data)
        return pin.folder

    monkeypatch.setattr(huggingface, "download_revision", download)
    return commits


def test_main_uploads_the_replies_the_losses_and_the_judge_logs_and_nothing_else(runs, sent, logs):
    attempt = json.dumps({"benchmark": "mt_bench", "prompt_id": "mt_81", "turn": 1, "request": "r", "status": "ok"})
    published = {
        "qwen3-0.6b/sft/seed42/generations.jsonl": GENERATIONS,
        "qwen3-0.6b/sft/seed42/gen_summary.json": '{"arm": "sft"}\n',
        "qwen3-1.7b/audit_dpo/seed42/generations.jsonl": GENERATIONS,
        "qwen3-1.7b/audit_dpo/seed42/gen_summary_arena_hard.json": '{"benchmarks": ["arena_hard"]}\n',
        "eval/gpt-4o/qwen3-0.6b_sft_seed42.jsonl": f"{attempt}\n{attempt}\n",
        "eval/deepseek-v4.1-flash/qwen3-1.7b_audit_dpo_seed42.jsonl": f"{attempt}\n",
        "eval/gpt-6-luna/qwen3-0.6b_sft_seed42.jsonl": f"{attempt}\n{attempt}\n{attempt}\n",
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
        "eval/grok-4.20/qwen3-0.6b_sft_seed42.jsonl",  # not one of the judges
        "eyeball/qwen3-1.7b-sft.json",
    ]
    for path, text in published.items():
        runs(path, text)
    for path in left_out:
        runs(path, GENERATIONS)
    publish.main()
    ((repo, files, delete, parent),) = sent
    assert parent == audit_dpo.config.REVISIONS["eval"].revision  # onto the pinned revision only
    assert repo == publish.REPO == "eval" and delete == []
    assert sorted(files) == sorted(["README.md", *published])
    assert all(files[path] == text.encode() for path, text in published.items())
    header = "| Run | gpt-4o attempts | deepseek-v4.1-flash attempts | gpt-6-luna attempts | hy4-flash attempts |"
    assert header in files["README.md"]
    assert "| qwen3-0.6b/sft/seed42 | 2 | 0 | 3 | 0 |" in files["README.md"]
    assert "| qwen3-1.7b/audit_dpo/seed42 | 0 | 1 | 0 | 0 |" in files["README.md"]
    out = "\n".join(logs())
    assert "publishing 9 files of 2 pulled runs" in out
    assert pins.read().eval == COMMIT and f"pinned the eval revision {COMMIT}" in out  # once read back as sent


def test_a_revision_that_does_not_read_back_as_uploaded_is_not_pinned(runs, sent, monkeypatch):
    runs("eval/gpt-4o/qwen3-0.6b_sft_seed42.jsonl")
    before = pins.read()
    monkeypatch.setattr(huggingface, "download_revision", lambda pin: pin.folder)  # a revision holding none of them
    with pytest.raises(SystemExit, match="does not hold"):
        publish.main()
    assert pins.read() == before


def test_a_judge_no_longer_in_the_config_has_its_pinned_logs_deleted(runs, sent):
    pinned = audit_dpo.config.REVISIONS[publish.REPO].folder / "eval"
    for folder in ("deepseek-v3.1", "gpt-4o"):
        (pinned / folder).mkdir(parents=True)
        (pinned / folder / "qwen3-0.6b_sft_seed42.jsonl").write_text("{}\n")
    (pinned / "judgments_mt_bench.parquet").write_text("PAR1")
    runs("eval/gpt-4o/qwen3-0.6b_sft_seed42.jsonl")
    publish.main()
    assert sent[0][2] == ["eval/deepseek-v3.1/"]


def test_the_card_names_every_judge_its_api_and_every_kind_of_file(runs):
    card = publish.card([])
    assert card.startswith("---\nlicense: cc-by-nc-4.0\nconfigs:\n- config_name: replies\n")
    assert 'data_files: "eval/*/*.jsonl"' in card and "CC BY-NC 4.0" in card
    for name, pin in config.JUDGES.items():
        assert f"`{name}` ({pin['model']}" in card and f"{name} attempts" in card
    for word in ("generations.jsonl", "gen_summary.json", "_seed<k>.jsonl", "`chosen_tokens`", "before truncation"):
        assert word in card
    assert "MT-Bench and, where run, Arena-Hard-Auto v0.1) |" in card and "gen_summary_arena_hard.json` |" in card
    assert "so are the Arena-Hard-Auto v0.1 questions\n(`lmarena-ai/arena-hard-auto-v0.1`)" in card
    judges = "(`gpt-4o` (openai/gpt-4o-2024-08-06, deprecated), "
    judges += "`deepseek-v4.1-flash` (deepseek/deepseek-v4.1-flash-1214), "
    assert judges + "`gpt-6-luna` (gpt-6-luna) and `hy4-flash` (tencent/hy4-flash))" in card.replace("\n", " ")
    for words in ("OpenAI's own API, on its Flex tier. That is not zero data retention", "up to 30 days"):
        assert words in card.replace("\n", " ")
    for words in (
        "shuts `gpt-4o-2024-08-06` down on 2027-01-14 and names GPT-6 Luna its replacement, so GPT-4o is deprecated",
        "still scored, but the project's tables and figures leave them out",
        "no completion is stored",
    ):
        assert words in card.replace("\n", " ")
    assert "OpenRouter's account user id and OpenAI's organization and project ids are removed" in card


def test_judge_logs_alone_are_published(runs, sent):
    runs("eval/gpt-4o/qwen3-0.6b_sft_seed42.jsonl")
    publish.main()
    assert sorted(sent[0][1]) == ["README.md", "eval/gpt-4o/qwen3-0.6b_sft_seed42.jsonl"]


def test_nothing_to_publish_stops_before_any_upload(runs, sent):
    runs("data/full_dpo.parquet")
    with pytest.raises(SystemExit, match="no pulled replies or judge logs"):
        publish.main()
    assert sent == []


def test_a_published_reply_changed_under_runs_stops_before_any_upload(runs, sent):
    pinned = audit_dpo.config.REVISIONS[publish.REPO].folder / "qwen3-0.6b/sft/seed42/generations.jsonl"
    pinned.parent.mkdir(parents=True)
    pinned.write_text(GENERATIONS, encoding="utf-8", newline="\n")
    runs("qwen3-0.6b/sft/seed42/generations.jsonl", GENERATIONS.replace('"A"', '"B"', 1))
    with pytest.raises(SystemExit, match="not as published .*qwen3-0.6b/sft/seed42/generations.jsonl"):
        publish.main()
    assert sent == []


def test_a_run_whose_replies_lack_items_stops_before_any_upload(runs, sent):
    runs("qwen3-0.6b/sft/seed42/generations.jsonl", GENERATIONS.split("\n", 1)[1])
    with pytest.raises(SystemExit, match="lacks items"):
        publish.main()
    assert sent == []
