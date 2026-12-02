"""Tests of audit_dpo/ultrafeedback.py on small fake inputs, and of the real sources when the data is downloaded."""

import json

import pandas as pd
import pytest
from conftest import REV, needs_data

from audit_dpo import config, ultrafeedback

SOURCES = ["evol_instruct", "false_qa", "flan", "sharegpt", "truthful_qa", "ultrachat"]


def fake_pins(monkeypatch, tmp_path, files):
    """Pin each ``{name: file}`` at repo r, revision REV under tmp_path; return the folder they go in."""
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(
        config, "INPUTS", {name: config.Pin(repo="r", revision=REV, file=f) for name, f in files.items()}
    )
    folder = tmp_path / "data/hf/datasets/r" / REV
    folder.mkdir(parents=True)
    return folder


def write_raw(path, instructions):
    """Write a fake raw UltraFeedback file: one JSON object per line, raw UTF-8, extra fields like the real ones."""
    rows = [{"source": "x", "instruction": text, "completions": []} for text in instructions]
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def fake_uf(n=20):
    """Return pairs p00..p19, a duplicated prompt_id and a pair the selector lacks; every third pair is a GPT-4 tie."""
    ids = [f"p{i:02d}" for i in range(n)] + ["dup", "dup", "unranked"]
    rejected = [8.0 if i % 3 == 0 else 7.0 for i in range(len(ids))]
    return pd.DataFrame({"uf_row": range(len(ids)), "prompt_id": ids, "score_chosen": 8.0, "score_rejected": rejected})


def fake_selector(n=20):
    """Return learning orders that fall as i rises, with p05 and p06 tied, and one for the duplicated id."""
    orders = {f"p{i:02d}": f"0.{900 - 10 * i}1" for i in range(n)} | {"dup": "0.51"}
    orders["p06"] = orders["p05"]
    return pd.DataFrame({"prompt_id": list(orders), "learning_order": list(orders.values())})


def test_read_uf_takes_the_answer_turns_and_their_lengths(monkeypatch, tmp_path):
    folder = fake_pins(monkeypatch, tmp_path, {"uf_binarized": "train.parquet"})

    def turns(prompt, answer):
        return [{"content": prompt, "role": "user"}, {"content": answer, "role": "assistant"}]

    uf = {"prompt": ["q1", "é q2"], "prompt_id": ["b", "a"], "score_chosen": [8.0, 5.0], "score_rejected": [7.0, 5.0]}
    uf |= {
        "chosen": [turns("q1", "long answer"), turns("é q2", " é\n")],
        "rejected": [turns("q1", "no"), turns("é q2", "")],
    }
    pd.DataFrame(uf).to_parquet(folder / "train.parquet")
    assert ultrafeedback.read_uf().to_dict("list") == {
        "uf_row": [0, 1],
        "prompt_id": ["b", "a"],
        "instruction": ["q1", "é q2"],
        "chosen_text": ["long answer", " é\n"],
        "rejected_text": ["no", ""],
        "score_chosen": [8.0, 5.0],
        "score_rejected": [7.0, 5.0],
        "lc": [11, 3],
        "lr": [2, 0],
    }


def test_read_selector_keeps_each_learning_order_as_written(monkeypatch, tmp_path):
    folder = fake_pins(monkeypatch, tmp_path, {"selector": "order.csv"})
    (folder / "order.csv").write_text("prompt_id,learning_order,x\na,0.12345678901234567891,1\nNA,0.5,2\n")
    orders = {"prompt_id": ["a", "NA"], "learning_order": ["0.12345678901234567891", "0.5"]}
    assert ultrafeedback.read_selector().to_dict("list") == orders


@pytest.mark.parametrize("order", ["0.50", "1.25", "0.5e-3", "", " 0.5", "0.", "0.0"])
def test_read_selector_stops_on_a_learning_order_text_order_would_misrank(monkeypatch, tmp_path, order):
    folder = fake_pins(monkeypatch, tmp_path, {"selector": "order.csv"})
    (folder / "order.csv").write_text(f"prompt_id,learning_order\na,0.7\nb,{order}\n")
    with pytest.raises(ValueError, match="a learning_order is not 0"):
        ultrafeedback.read_selector()


def test_rank_pairs_sorts_by_learning_order_then_prompt_id_and_adds_the_slices():
    pairs = ultrafeedback.rank_pairs(fake_uf(), fake_selector())
    easiest_first = [*range(19, 6, -1), 5, 6, *range(4, -1, -1)]  # p05 and p06 tie and are split by prompt_id
    assert pairs.prompt_id.tolist() == [f"p{i:02d}" for i in easiest_first]  # no "dup", no "unranked"
    assert pairs["rank"].tolist() == list(range(20))
    assert pairs.slice.tolist() == [config.E20] * 4 + [config.MID] * 6 + [config.H50] * 10
    assert pairs.in_h50.tolist() == [False] * 10 + [True] * 10
    assert pairs.tie.tolist() == (pairs.score_chosen == pairs.score_rejected).tolist() and pairs.tie.any()
    backwards = ultrafeedback.rank_pairs(fake_uf().iloc[::-1], fake_selector().iloc[::-1])
    pd.testing.assert_frame_equal(backwards, pairs)


def test_load_ranked_pairs_stops_unless_the_count_is_the_pinned_one(monkeypatch):
    monkeypatch.setattr(ultrafeedback, "read_uf", fake_uf)
    monkeypatch.setattr(ultrafeedback, "read_selector", fake_selector)
    monkeypatch.setattr(config, "N_PAIRS", 20)
    assert len(ultrafeedback.load_ranked_pairs()) == 20
    monkeypatch.setattr(config, "N_PAIRS", 21)
    with pytest.raises(ValueError, match="expected 21 ranked pairs, got 20"):
        ultrafeedback.load_ranked_pairs()


def test_sources_find_each_exact_instruction_in_the_raw_files(monkeypatch, tmp_path):
    raw = {f"uf_raw_{s}": f"{s}.jsonl" for s in ["sharegpt", "flan", "false_qa"]}  # not in name order
    folder = fake_pins(monkeypatch, tmp_path, raw | {"uf_binarized": "other.jsonl"})
    write_raw(folder / "flan.jsonl", ["translate this", "é 日本", "in two files"])
    write_raw(folder / "false_qa.jsonl", ["why is the sun cold?"])
    write_raw(folder / "sharegpt.jsonl", ["hi", "in two files", " padded\nover two lines "])
    write_raw(folder / "other.jsonl", ["not a raw file"])
    asked = ["hi", "translate this", "why is the sun cold?", "é 日本", "in two files", " padded\nover two lines "]
    asked += ["not a raw file", "Hi", "padded\nover two lines"]
    found = ultrafeedback.sources(pd.Series(asked, index=range(10, 19)))
    assert found.name == "source" and found.index.tolist() == list(range(10, 19))
    expected = ["sharegpt", "flan", "false_qa", "flan", "flan", "sharegpt", "none", "none", "none"]
    assert found.fillna("none").tolist() == expected  # exact text only; the first file in name order wins


def test_regime_of_every_source():
    regime = ultrafeedback.regime(pd.Series(SOURCES, index=range(5, 11)))
    assert regime.name == "regime" and regime.index.tolist() == list(range(5, 11))
    assert regime.tolist() == ["chat", "task", "task", "chat", "chat", "chat"]


def test_real_pins_are_the_six_raw_files_at_one_revision():
    pins = {name: pin for name, pin in config.INPUTS.items() if name.startswith("uf_raw_")}
    assert list(ultrafeedback.raw_paths()) == SOURCES
    assert {pin.repo for pin in pins.values()} == {"openbmb/UltraFeedback"}
    assert len({pin.revision for pin in pins.values()}) == 1
    assert {pin.file for pin in pins.values()} == {f"{s}.jsonl" for s in SOURCES}


@needs_data
def test_ranked_pair_sources_and_regimes(raw_sources):
    """Every ranked pair's prompt has a source, with the recorded counts per source and regime."""
    assert raw_sources.value_counts().to_dict() == {
        "flan": 19886,
        "sharegpt": 19238,
        "evol_instruct": 9671,
        "ultrachat": 9616,
        "false_qa": 2268,
    }
    assert ultrafeedback.regime(raw_sources).value_counts().to_dict() == {"chat": 38525, "task": 22154}
