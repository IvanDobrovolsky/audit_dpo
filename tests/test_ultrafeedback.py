import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from audit_dpo import constants, ultrafeedback

UF = constants.repo_path(constants.INPUTS["uf_binarized"]["local"])
SEL = constants.repo_path(constants.INPUTS["selector"]["local"])
RAW = [constants.repo_path(pin["local"]) for name, pin in constants.INPUTS.items() if name.startswith("uf_raw_")]
needs_data = pytest.mark.skipif(
    not (UF.exists() and SEL.exists() and RAW and all(p.exists() for p in RAW)), reason="pinned data not present"
)

ALL_SOURCES = ["evol_instruct", "false_qa", "flan", "sharegpt", "truthful_qa", "ultrachat"]


def _uf(rows):
    df = pd.DataFrame(rows, columns=["prompt_id", "chosen_text", "rejected_text", "score_chosen", "score_rejected"])
    df["uf_row"] = range(len(df))
    df["instruction"] = "q"
    df["lc"] = df.chosen_text.str.len()
    df["lr"] = df.rejected_text.str.len()
    df["identical_text"] = df.chosen_text == df.rejected_text
    return df


def _setup(n=20):
    rows = [(f"p{i:02d}", f"c{i}", f"r{i}", 8.0, 7.0 if i % 3 else 8.0) for i in range(n)]
    rows += [("dup", "x", "y", 5.0, 4.0), ("dup", "x2", "y2", 5.0, 4.0), ("same", "t", "t", 6.0, 3.0)]
    uf = _uf(rows)
    # learning_order falls as i rises; p05 and p06 tie
    los = {f"p{i:02d}": f"0.{900 - 10 * i}1" for i in range(n)}
    los["p05"] = los["p06"]
    sel = pd.DataFrame({"prompt_id": list(los) + ["dup"], "learning_order": list(los.values()) + ["0.51"]})
    exp = {
        "n_rows_raw": n + 3,
        "n_duplicated_ids": 1,
        "n_duplicated_rows": 2,
        "n_pairs": n,
        "n_missing_from_selector": 1,
        "e20": int(0.2 * n),
        "h50": n // 2,
        "strata_expected": {},
    }
    return uf, sel, exp


def test_rank_pairs_sorting_slices_and_controls():
    uf, sel, exp = _setup()
    pairs, checks = ultrafeedback.rank_pairs(uf, sel, exp)
    assert len(pairs) == 20 and list(pairs["rank"]) == list(range(20))
    assert list(pairs.learning_order) == sorted(pairs.learning_order)
    tied = pairs[pairs.learning_order == pairs.learning_order[pairs.prompt_id == "p05"].iat[0]]
    assert list(tied.prompt_id) == ["p05", "p06"]  # ties broken by prompt_id
    backwards, _ = ultrafeedback.rank_pairs(uf.iloc[::-1].reset_index(drop=True), sel, exp)
    assert list(backwards.prompt_id) == list(pairs.prompt_id)
    assert (pairs.slice == "E20").sum() == 4 and (pairs.slice == "H50").sum() == 10 and pairs.in_h50.sum() == 10
    assert checks["missing_all_identical_text"] and "dup" not in set(pairs.prompt_id)
    assert checks["max_rows_per_duplicated_id"] == 2 and checks["selector_extra_ids_are_duplicated_ids"]


def test_rank_pairs_refuses_bad_input():
    uf, sel, exp = _setup()
    pairs, _ = ultrafeedback.rank_pairs(uf, sel, exp)
    # tie the last E20 row with the first middle row
    a, b = pairs.prompt_id.iat[3], pairs.prompt_id.iat[4]
    tied = sel.copy()
    tied.loc[tied.prompt_id == b, "learning_order"] = tied.loc[tied.prompt_id == a, "learning_order"].iat[0]
    with pytest.raises(AssertionError, match="boundary"):
        ultrafeedback.rank_pairs(uf, tied, exp)
    with pytest.raises(AssertionError):
        ultrafeedback.rank_pairs(uf, sel, {**exp, "n_pairs": 19})
    with pytest.raises(AssertionError, match="not unique"):
        ultrafeedback.rank_pairs(uf, pd.concat([sel, sel.iloc[:1]]), exp)
    # string order equals decimal order only for 0.<digits> without a trailing zero
    for lo in ("0.50", "1e-3"):
        with pytest.raises(AssertionError, match="learning_order strings"):
            ultrafeedback.rank_pairs(uf, pd.DataFrame({"prompt_id": ["a"], "learning_order": [lo]}), exp)


def _write(path, instructions):
    """Write a fake raw UltraFeedback file: one JSON object per line, with extra fields like the real files.

    Non-ASCII text is written as raw UTF-8 (not as escapes). Where the default encoding is not UTF-8 (Windows), the
    tests therefore also check that the files are read as UTF-8.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for ins in instructions:
            fh.write(json.dumps({"source": "x", "instruction": ins, "completions": []}, ensure_ascii=False) + "\n")
    return path


def _fake_pins(monkeypatch, tmp_path, inputs):
    """Point ``constants.INPUTS`` and ``constants.repo_path`` at fake pins under ``tmp_path``."""
    monkeypatch.setattr(constants, "INPUTS", inputs)
    monkeypatch.setattr(constants, "REPO_ROOT", tmp_path)


def test_verify_input_checks_the_pinned_sha256(monkeypatch, tmp_path):
    path = _write(tmp_path / "raw/flan.jsonl", ["q"])
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    pin = {"repo": "r", "revision": "v", "local": "raw/flan.jsonl", "sha256": sha}
    _fake_pins(monkeypatch, tmp_path, {"good": pin, "bad": {**pin, "sha256": "0" * 64}})
    assert ultrafeedback.verify_input("good") == {
        "repo": "r",
        "revision": "v",
        "path": "raw/flan.jsonl",
        "sha256": sha,
        "matches_pin": True,
    }
    with pytest.raises(AssertionError, match="bad: sha256"):
        ultrafeedback.verify_input("bad")


def test_sources_and_regime_on_fake_files(tmp_path):
    paths = {
        "flan": _write(tmp_path / "flan.jsonl", ["translate this", "é 日本"]),
        "false_qa": _write(tmp_path / "false_qa.jsonl", ["why is the sun cold?"]),
        "sharegpt": _write(tmp_path / "sharegpt.jsonl", ["write me a poem", "hi"]),
    }
    ins = pd.Series(["hi", "translate this", "why is the sun cold?", "é 日本", "hi"], index=[10, 3, 7, 0, 4])
    src = ultrafeedback.sources(ins, paths)
    assert src.name == "source" and list(src.index) == [10, 3, 7, 0, 4]
    assert list(src) == ["sharegpt", "flan", "false_qa", "flan", "sharegpt"]
    reg = ultrafeedback.regime(src)
    assert reg.name == "regime" and list(reg.index) == [10, 3, 7, 0, 4]
    assert list(reg) == ["chat", "task", "task", "task", "chat"]


def test_regime_of_every_source():
    reg = ultrafeedback.regime(pd.Series(ALL_SOURCES))
    assert dict(zip(ALL_SOURCES, reg, strict=True)) == {
        "evol_instruct": "chat",
        "false_qa": "task",
        "flan": "task",
        "sharegpt": "chat",
        "truthful_qa": "chat",
        "ultrachat": "chat",
    }


def test_first_file_in_alphabetical_order_wins(tmp_path):
    # the dict is deliberately not in alphabetical order; "evol_instruct.jsonl" sorts before "flan.jsonl"
    paths = {
        "flan": _write(tmp_path / "flan.jsonl", ["shared", "only flan"]),
        "evol_instruct": _write(tmp_path / "evol_instruct.jsonl", ["shared"]),
    }
    assert list(ultrafeedback.sources(pd.Series(["shared", "only flan"]), paths)) == ["evol_instruct", "flan"]


def test_unknown_instruction_raises(tmp_path):
    paths = {"flan": _write(tmp_path / "flan.jsonl", ["known"])}
    with pytest.raises(ValueError, match="1 of 3 instructions are in no raw UltraFeedback file"):
        ultrafeedback.sources(pd.Series(["known", "unknown", "known"]), paths)


def test_text_must_match_exactly(tmp_path):
    exact = ["Hello world", " padded\nover two lines "]
    paths = {"flan": _write(tmp_path / "flan.jsonl", exact)}
    assert list(ultrafeedback.sources(pd.Series(exact), paths)) == ["flan", "flan"]  # spaces and newlines are kept
    for near_miss in ["hello world", "Hello world ", " Hello world", "padded\nover two lines"]:
        with pytest.raises(ValueError, match="1 of 1 instructions"):
            ultrafeedback.sources(pd.Series([near_miss]), paths)


@pytest.mark.parametrize("missing", [None, np.nan])
def test_regime_refuses_missing_source(missing):
    with pytest.raises(ValueError, match="1 of 3 sources are missing"):
        ultrafeedback.regime(pd.Series(["flan", missing, "sharegpt"]))


def test_raw_paths_reads_only_uf_raw_pins(monkeypatch, tmp_path):
    for f in ["raw/sharegpt.jsonl", "raw/flan.jsonl", "other.jsonl"]:
        _write(tmp_path / f, ["q"])
    _fake_pins(
        monkeypatch,
        tmp_path,
        {
            "uf_raw_sharegpt": {"local": "raw/sharegpt.jsonl"},
            "uf_raw_flan": {"local": "raw/flan.jsonl"},
            "uf_binarized": {"local": "other.jsonl"},
        },
    )
    paths = ultrafeedback.raw_paths()
    assert list(paths) == ["flan", "sharegpt"]  # alphabetical, and the non-raw pin is ignored
    assert paths == {"flan": tmp_path / "raw/flan.jsonl", "sharegpt": tmp_path / "raw/sharegpt.jsonl"}


def test_sources_defaults_to_the_pinned_files(monkeypatch, tmp_path):
    _write(tmp_path / "raw/flan.jsonl", ["a"])
    _write(tmp_path / "raw/ultrachat.jsonl", ["b"])
    _fake_pins(
        monkeypatch,
        tmp_path,
        {"uf_raw_flan": {"local": "raw/flan.jsonl"}, "uf_raw_ultrachat": {"local": "raw/ultrachat.jsonl"}},
    )
    assert list(ultrafeedback.sources(pd.Series(["b", "a"]))) == ["ultrachat", "flan"]


def test_missing_raw_file_raises(monkeypatch, tmp_path):
    _write(tmp_path / "raw/sharegpt.jsonl", ["q"])
    _fake_pins(
        monkeypatch,
        tmp_path,
        {"uf_raw_flan": {"local": "raw/flan.jsonl"}, "uf_raw_sharegpt": {"local": "raw/sharegpt.jsonl"}},
    )
    with pytest.raises(FileNotFoundError, match=r"1 raw UltraFeedback file\(s\) missing.*flan\.jsonl"):
        ultrafeedback.raw_paths()
    with pytest.raises(FileNotFoundError):
        ultrafeedback.sources(pd.Series(["q"]))  # the default path stops too, instead of calling everything "chat"


def test_no_raw_pins_raises(monkeypatch, tmp_path):
    _fake_pins(monkeypatch, tmp_path, {"uf_binarized": {"local": "other.jsonl"}})
    with pytest.raises(FileNotFoundError, match="no 'uf_raw_\\*' inputs"):
        ultrafeedback.raw_paths()


def test_real_pins_are_the_six_raw_files_at_one_revision():
    pins = {name: pin for name, pin in constants.INPUTS.items() if name.startswith("uf_raw_")}
    assert sorted(pins) == [f"uf_raw_{s}" for s in ALL_SOURCES]
    assert {pin["repo"] for pin in pins.values()} == {"openbmb/UltraFeedback"}
    assert len({pin["revision"] for pin in pins.values()}) == 1
    for name, pin in pins.items():
        assert pin["file"] == name.removeprefix("uf_raw_") + ".jsonl"
        assert pin["local"] == f"data/hf/datasets/{pin['repo']}/{pin['revision']}/{pin['file']}"
        assert len(pin["sha256"]) == 64 and int(pin["sha256"], 16) >= 0


@needs_data
def test_ranked_pair_sources_and_regimes():
    """Every ranked pair's prompt has a source, with the recorded counts per source and regime."""
    pairs, _ = ultrafeedback.load_ranked_pairs()
    src = ultrafeedback.sources(pairs.instruction)
    assert src.value_counts().to_dict() == {
        "flan": 19886,
        "sharegpt": 19238,
        "evol_instruct": 9671,
        "ultrachat": 9616,
        "false_qa": 2268,
    }
    assert ultrafeedback.regime(src).value_counts().to_dict() == {"chat": 38525, "task": 22154}
