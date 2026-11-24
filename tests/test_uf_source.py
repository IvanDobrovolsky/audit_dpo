import json

import numpy as np
import pandas as pd
import pytest

from audit_dpo import constants, frame, uf_source

C = constants.load()
UF = constants.repo_path(C["inputs"]["uf_binarized"]["local"])
SEL = constants.repo_path(C["inputs"]["selector"]["local"])
RAW = [constants.repo_path(pin["local"]) for name, pin in C["inputs"].items() if name.startswith("uf_raw_")]
needs_data = pytest.mark.skipif(
    not (UF.exists() and SEL.exists() and RAW and all(p.exists() for p in RAW)), reason="pinned data not present"
)

ALL_SOURCES = ["evol_instruct", "false_qa", "flan", "sharegpt", "truthful_qa", "ultrachat"]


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
    """Point ``constants.load`` and ``constants.repo_path`` at a fake ``inputs`` block under ``tmp_path``."""
    monkeypatch.setattr(constants, "load", lambda: {"inputs": inputs})
    monkeypatch.setattr(constants, "REPO_ROOT", tmp_path)


def test_sources_and_regime_on_fake_files(tmp_path):
    paths = {
        "flan": _write(tmp_path / "flan.jsonl", ["translate this", "é 日本"]),
        "false_qa": _write(tmp_path / "false_qa.jsonl", ["why is the sun cold?"]),
        "sharegpt": _write(tmp_path / "sharegpt.jsonl", ["write me a poem", "hi"]),
    }
    ins = pd.Series(["hi", "translate this", "why is the sun cold?", "é 日本", "hi"], index=[10, 3, 7, 0, 4])
    src = uf_source.sources(ins, paths)
    assert src.name == "source" and list(src.index) == [10, 3, 7, 0, 4]
    assert list(src) == ["sharegpt", "flan", "false_qa", "flan", "sharegpt"]
    reg = uf_source.regime(src)
    assert reg.name == "regime" and list(reg.index) == [10, 3, 7, 0, 4]
    assert list(reg) == ["chat", "task", "task", "task", "chat"]


def test_regime_of_every_source():
    reg = uf_source.regime(pd.Series(ALL_SOURCES))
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
    assert uf_source.source_map(paths) == {"shared": "evol_instruct", "only flan": "flan"}
    assert list(uf_source.sources(pd.Series(["shared", "only flan"]), paths)) == ["evol_instruct", "flan"]


def test_unknown_instruction_raises(tmp_path):
    paths = {"flan": _write(tmp_path / "flan.jsonl", ["known"])}
    with pytest.raises(ValueError, match="1 of 3 instructions are in no raw UltraFeedback file"):
        uf_source.sources(pd.Series(["known", "unknown", "known"]), paths)


def test_text_must_match_exactly(tmp_path):
    exact = ["Hello world", " padded\nover two lines "]
    paths = {"flan": _write(tmp_path / "flan.jsonl", exact)}
    assert list(uf_source.sources(pd.Series(exact), paths)) == ["flan", "flan"]  # spaces and newlines are kept
    for near_miss in ["hello world", "Hello world ", " Hello world", "padded\nover two lines"]:
        with pytest.raises(ValueError, match="1 of 1 instructions"):
            uf_source.sources(pd.Series([near_miss]), paths)


@pytest.mark.parametrize("missing", [None, np.nan])
def test_regime_refuses_missing_source(missing):
    with pytest.raises(ValueError, match="1 of 3 sources are missing"):
        uf_source.regime(pd.Series(["flan", missing, "sharegpt"]))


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
    paths = uf_source.raw_paths()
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
    assert list(uf_source.sources(pd.Series(["b", "a"]))) == ["ultrachat", "flan"]


def test_missing_raw_file_raises(monkeypatch, tmp_path):
    _write(tmp_path / "raw/sharegpt.jsonl", ["q"])
    _fake_pins(
        monkeypatch,
        tmp_path,
        {"uf_raw_flan": {"local": "raw/flan.jsonl"}, "uf_raw_sharegpt": {"local": "raw/sharegpt.jsonl"}},
    )
    with pytest.raises(FileNotFoundError, match=r"1 raw UltraFeedback file\(s\) missing.*flan\.jsonl"):
        uf_source.raw_paths()
    with pytest.raises(FileNotFoundError):
        uf_source.sources(pd.Series(["q"]))  # the default path stops too, instead of calling everything "chat"


def test_no_raw_pins_raises(monkeypatch, tmp_path):
    _fake_pins(monkeypatch, tmp_path, {"uf_binarized": {"local": "other.jsonl"}})
    with pytest.raises(FileNotFoundError, match="no 'uf_raw_\\*' inputs"):
        uf_source.raw_paths()


def test_real_pins_are_the_six_raw_files_at_one_revision():
    pins = {name: pin for name, pin in C["inputs"].items() if name.startswith("uf_raw_")}
    assert sorted(pins) == [f"uf_raw_{s}" for s in ALL_SOURCES]
    assert {pin["repo"] for pin in pins.values()} == {"openbmb/UltraFeedback"}
    assert len({pin["revision"] for pin in pins.values()}) == 1
    for name, pin in pins.items():
        assert pin["file"] == name.removeprefix("uf_raw_") + ".jsonl"
        assert pin["local"] == f"data/hf/datasets/{pin['repo']}/{pin['revision']}/{pin['file']}"
        assert len(pin["sha256"]) == 64 and int(pin["sha256"], 16) >= 0


@needs_data
def test_frame_sources_and_regimes():
    """Every frame prompt has a source; counts as stated in audit_dpo/uf_source.py and Experiment 3's results."""
    fr = frame.build_frame(frame.load_uf(UF), frame.load_selector(SEL)).frame
    src = uf_source.sources(fr.instruction)
    assert src.value_counts().to_dict() == {
        "flan": 19886,
        "sharegpt": 19238,
        "evol_instruct": 9671,
        "ultrachat": 9616,
        "false_qa": 2268,
    }
    assert uf_source.regime(src).value_counts().to_dict() == {"chat": 38525, "task": 22154}
