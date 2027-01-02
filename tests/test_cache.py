"""Tests for the cache: one computation per key, values and tables read back exactly, keys that follow the code."""

import json
import math

import numpy as np
import pandas as pd

import audit_dpo.config
from audit_dpo import cache

ROOT = audit_dpo.config.REPO_ROOT / "audit_dpo"


def test_sources_follow_imports_at_any_depth():
    """The comparison's code holds its own file, the fit code it imports, the root package and no figure script."""
    files = set(cache.sources("audit_dpo.analysis.comparison"))
    assert {ROOT / "analysis/comparison.py", ROOT / "eval/alpaca_eval.py", ROOT / "__init__.py"} <= files
    assert ROOT / "figures/overview.py" not in files


def test_sources_resolve_relative_imports():
    """sampling.py's only import of the repo, `from .config import SEED`, brings in audit_dpo/config.py."""
    assert ROOT / "config.py" in cache.sources("audit_dpo.sampling")


def test_cached_computes_once_per_key(empty_cache):
    """The same inputs read the kept value back, other inputs compute again, and each key leaves one whole file."""
    calls = []

    def compute():
        calls.append(1)
        return {"rows": [0.1 + 0.2, math.nan, -0.0, np.float64(1) / 3], "n": 3, "complete": True}

    first, again = (cache.cached("test", [b"a"], compute) for _ in range(2))
    cache.cached("test", [b"b"], compute)
    assert len(calls) == 2
    assert json.dumps(first) == json.dumps(again)
    assert [type(x) for x in first["rows"]] == [float] * 4 and first["rows"][3] == 1 / 3
    assert math.isnan(first["rows"][1]) and math.copysign(1, first["rows"][2]) == -1
    assert sorted(path.suffix for path in empty_cache.iterdir()) == [".json", ".json"]


def loaded_code(tmp_path, monkeypatch, text):
    """Return a code file holding text, as if this run had imported it, and make it a computation's only code."""
    code = tmp_path / "code.py"
    code.write_text(text)
    monkeypatch.setattr(cache, "sources", lambda name: [code])
    monkeypatch.setitem(cache.LOADED, code, code.stat().st_mtime_ns)
    return code


def edited(code, monkeypatch):
    """Give a code file an import time before its own, as if it was edited after this run imported it."""
    # Not os.utime by 1 ns: NTFS keeps a file's time in steps of 100 ns, so Windows rounds such an edit away.
    monkeypatch.setitem(cache.LOADED, code, cache.LOADED[code] - 1)


def test_cached_follows_the_code(empty_cache, tmp_path, monkeypatch):
    """A run whose code differs computes again."""
    calls = []
    for text in ("a = 1\n", "a = 1\n", "a = 2\n"):
        loaded_code(tmp_path, monkeypatch, text)
        cache.cached("test", [], lambda: calls.append(1))
    assert len(calls) == 2


def test_cached_keeps_nothing_after_an_edit_during_the_run(empty_cache, tmp_path, monkeypatch, logs):
    """Code edited since the run imported it is computed every time and never kept, whatever its key."""
    edited(loaded_code(tmp_path, monkeypatch, "a = 1\n"), monkeypatch)
    calls = []
    for _ in range(2):
        cache.cached("test", [], lambda: calls.append(1))
    assert len(calls) == 2 and not list(empty_cache.iterdir())
    assert "test: its code changed while this run ran, so computed again and not kept" in logs()


def test_cached_tables_read_back_every_column_in_order(empty_cache):
    """Tables come back from parquet with their order, dtypes, missing values and index, and compute once."""
    calls = []
    first = pd.DataFrame({"n": [1, 2], "x": [0.1 + 0.2, math.nan], "s": ["a", None], "ok": [True, False]})
    tables = {"z": first, "a": pd.DataFrame({"y": [1 / 3]}), "results": pd.DataFrame()}

    def compute():
        calls.append(1)
        return tables

    for _ in range(2):
        back = cache.cached_tables("test", [b"a"], compute)
        assert list(back) == ["z", "a", "results"] and all(back[k].equals(t) for k, t in tables.items())
        assert list(back["z"].dtypes) == list(first.dtypes)
    assert len(calls) == 1


def test_cached_tables_after_an_edit_read_back_as_if_kept(empty_cache, tmp_path, monkeypatch):
    """Code edited during the run gives the tables as parquet would have kept them, and keeps nothing."""
    edited(loaded_code(tmp_path, monkeypatch, "a = 1\n"), monkeypatch)
    back = cache.cached_tables("test", [], lambda: {"t": pd.DataFrame({"x": [1.5]})})
    assert back["t"].equals(pd.DataFrame({"x": [1.5]})) and not list(empty_cache.iterdir())
