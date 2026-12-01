"""Tests of train/bundle.py: each method's pairs, the swaps, the size check, the tar and the pinned build."""

import ast
import io
import json
import tarfile

import pandas as pd
import pytest
from conftest import needs_data

import audit_dpo.config
from audit_dpo.train import bundle, config, publish


def fake_pairs():
    """Return four ranked pairs with their subset columns and flips."""
    return pd.DataFrame(
        {
            "prompt_id": ["p3", "p1", "p2", "p0"],
            "instruction": ["q3", "q1", "q2", "q0"],
            "chosen_text": ["c3", "c1", "c2", "c0"],
            "rejected_text": ["r3", "r1", "r2", "r0"],
            "in_easy50": [1, 1, 0, 0],
            "in_rand50": [0, 1, 1, 0],
            "in_len50": [1, 0, 0, 1],
            "in_easylen50": [0, 0, 1, 1],
            "flip": [1, 0, 1, 0],
        }
    )


def content(column) -> list[str]:
    """Return the text of each one-message conversation in a column."""
    return [turns[0]["content"] for turns in column]


def test_each_method_keeps_its_pairs_and_only_audit_dpo_swaps_the_flips():
    pairs = fake_pairs()
    kept = {m: list(bundle.training_set(pairs, m).prompt_id) for m in audit_dpo.config.METHODS}
    assert kept == {
        "full_dpo": ["p0", "p1", "p2", "p3"],
        "selective_dpo": ["p1", "p3"],
        "audit_dpo": ["p0", "p1", "p2", "p3"],
        "rand50_dpo": ["p1", "p2"],
        "len50_dpo": ["p0", "p3"],
        "easylen50_dpo": ["p0", "p2"],
    }
    audit = bundle.training_set(pairs, "audit_dpo")
    assert content(audit.chosen) == ["c0", "c1", "r2", "r3"] and content(audit.rejected) == ["r0", "r1", "c2", "c3"]
    selective = bundle.training_set(pairs, "selective_dpo")
    assert list(selective.columns) == ["prompt_id", "prompt", "chosen", "rejected"]
    assert content(selective.chosen) == ["c1", "c3"]  # a flip is swapped only for Audit DPO
    assert selective.prompt[0] == [{"role": "user", "content": "q1"}]
    assert selective.chosen[0] == [{"role": "assistant", "content": "c1"}]


def test_the_check_stops_on_a_missing_subset_row_or_a_wrong_size(monkeypatch):
    pairs = fake_pairs()
    monkeypatch.setattr(audit_dpo.config, "N_PAIRS", 4)
    sets = {m: bundle.training_set(pairs, m) for m in audit_dpo.config.METHODS}
    bundle.check(pairs, sets)
    with pytest.raises(SystemExit, match="training set sizes"):
        bundle.check(pairs, sets | {"rand50_dpo": sets["full_dpo"]})
    with pytest.raises(SystemExit, match="no row in the length step's subsets"):
        bundle.check(pairs.assign(in_len50=[1, None, 0, 1]), sets)


def test_the_tar_is_byte_identical_on_a_rebuild_and_keeps_its_modes(tmp_path, monkeypatch):
    training = tmp_path / "training"
    (training / "__pycache__").mkdir(parents=True)
    (training / "train.py").write_text("x = 1\n")
    (training / "setup.sh").write_text("echo ok\n")
    (training / "__pycache__" / "train.cpython-312.pyc").write_bytes(b"cache")
    (training / ".DS_Store").write_bytes(b"finder")
    (training / ".pytest_cache").mkdir()
    (training / ".pytest_cache" / "v").write_text("x")
    monkeypatch.setattr(config, "GPU", training)
    files = bundle.training_files() | {"data/dpo.parquet": b"table"}
    assert sorted(files) == ["data/dpo.parquet", "setup.sh", "train.py"]
    first = bundle.pack(files)
    assert first == bundle.pack(dict(reversed(files.items())))
    with tarfile.open(fileobj=io.BytesIO(first)) as tar:
        members = {m.name: (m.mode, m.mtime) for m in tar.getmembers()}
    assert members == {
        "training_bundle/data/dpo.parquet": (0o644, 0),
        "training_bundle/setup.sh": (0o755, 0),
        "training_bundle/train.py": (0o644, 0),
    }


REPO_PACKAGES = {"audit_dpo"}  # the repository's one package


def repo_imports(source: str) -> list[str]:
    """Return the modules a file imports from the repository's own packages."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found += [a.name for a in node.names if a.name.split(".")[0] in REPO_PACKAGES]
        elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] in REPO_PACKAGES:
            found.append(node.module)
    return found


def test_the_host_code_imports_nothing_from_the_repository():
    breaking = "import torch\nfrom audit_dpo import config\nimport audit_dpo.panel.score\n"
    assert sorted(repo_imports(breaking)) == ["audit_dpo", "audit_dpo.panel.score"]
    found = {str(p): repo_imports(p.read_text(encoding="utf-8")) for p in config.GPU.rglob("*.py")}
    assert not any(found.values()), found


def test_the_bundle_points_at_the_pinned_training_sets():
    pin = audit_dpo.config.INPUTS["training_sets"]
    pointer = json.loads(bundle.dataset_pointer())
    assert pointer == {"repo": pin.repo, "revision": pin.revision, "methods": list(audit_dpo.config.METHODS)}
    assert pin.repo == f"{audit_dpo.config.HF_ORG}/{publish.REPO}"


@needs_data
def test_the_pinned_build(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(config, "BUNDLE", tmp_path / "training_bundle.tar")
    bundle.main()
    with tarfile.open(config.BUNDLE) as tar:
        names = set(tar.getnames())
    assert {"training_bundle/dataset.json", "training_bundle/README.md"} <= names
    assert not any(n.endswith(".parquet") for n in names)  # the instance loads the sets from Hugging Face
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    half = audit_dpo.config.N_PAIRS - audit_dpo.config.N_PAIRS // 2
    assert manifest["rows"] == {
        "full_dpo": audit_dpo.config.N_PAIRS,
        "selective_dpo": half,
        "audit_dpo": audit_dpo.config.N_PAIRS,
        "rand50_dpo": half,
        "len50_dpo": half,
        "easylen50_dpo": half,
        "validation": 2000,
    }
    dpo, audit = (pd.read_parquet(tmp_path / f"{m}.parquet").set_index("prompt_id") for m in ("full_dpo", "audit_dpo"))
    swapped = [a[0]["content"] != d[0]["content"] for a, d in zip(audit.chosen, dpo.chosen, strict=True)]
    assert sum(swapped) == manifest["audit_dpo_swapped"] == 4213
