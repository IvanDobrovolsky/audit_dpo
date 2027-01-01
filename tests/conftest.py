"""Shared test setup: no network, key or cache; the repo's log lines captured; data tests skipped without data/."""

import logging
import socket

import pyarrow.parquet as pq
import pytest

import audit_dpo.cache
import audit_dpo.log
import audit_dpo.panel.config
import audit_dpo.panel.judge
from audit_dpo import config, pins, ultrafeedback

REV = "0123456789abcdef0123456789abcdef01234567"  # a commit id for fake pins


def refuse_connection(*args, **kwargs):
    raise AssertionError("a test tried to open a network connection")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Block socket.connect and socket.create_connection in every test."""
    monkeypatch.setattr(socket.socket, "connect", refuse_connection)
    monkeypatch.setattr(socket, "create_connection", refuse_connection)


@pytest.fixture(autouse=True)
def no_keys(monkeypatch, tmp_path):
    """Point each API key and token file at a missing file of its own in tmp_path, so no test reads a real one."""
    for name in ("OPENROUTER_KEY_FILE", "OPENAI_KEY_FILE", "HF_TOKEN_FILE"):
        monkeypatch.setattr(config, name, str(tmp_path / f"missing-{name.lower()}"))


@pytest.fixture(autouse=True)
def empty_cache(monkeypatch, tmp_path_factory):
    """Point runs/cache/ at an empty folder of its own, so no test reads or writes the repo's."""
    folder = tmp_path_factory.mktemp("cache")
    monkeypatch.setattr(audit_dpo.cache, "CACHE", folder)
    return folder


@pytest.fixture(autouse=True)
def pins_copy(monkeypatch, tmp_path_factory):
    """Point the pins file at a copy of it in a folder of its own, so no test writes the repo's or finds it in tmp_path."""
    copy = tmp_path_factory.mktemp("pins") / "pins.json"
    copy.write_bytes(config.PINS_FILE.read_bytes())
    monkeypatch.setattr(config, "PINS_FILE", copy)
    return copy


@pytest.fixture
def confirmed_unpinned(pins_copy, monkeypatch):
    """Take Qwen3-0.6B's Confirmed runs out of the pins, as before they ran, so a test can pin them as new ones."""
    pinned = pins.read()
    kept = {arm: commit for arm, commit in pinned.checkpoints["qwen3-0.6b"].items() if arm not in config.ADDED_BACK}
    unpinned = config.Pins(eval=pinned.eval, checkpoints=pinned.checkpoints | {"qwen3-0.6b": kept})
    pins.write(unpinned)
    monkeypatch.setattr(config, "PINS", unpinned)


@pytest.fixture(autouse=True)
def logs(caplog):
    """Capture the repo's INFO log lines in every test; return a function giving the lines logged since its last call."""
    for name in audit_dpo.log.OURS:
        caplog.set_level(logging.INFO, logger=name)

    def read():
        lines = list(caplog.messages)
        caplog.clear()
        return lines

    return read


def pinned_data_present():
    """Return whether every pinned input is downloaded."""
    return all(pin.path.exists() for pin in config.INPUTS.values())


needs_data = pytest.mark.skipif(not pinned_data_present(), reason="pinned data not present")


@pytest.fixture(scope="session")
def ranked():
    """Return the pinned ranked pairs, loaded once for every data test."""
    return ultrafeedback.load_ranked_pairs()


@pytest.fixture(scope="session")
def raw_sources(ranked):
    """Return the raw UltraFeedback source of each ranked pair."""
    return ultrafeedback.sources(ranked.instruction)


@pytest.fixture
def panel_env(tmp_path, monkeypatch):
    """Point the panel at an empty published table, no logged answers and header-only label files in tmp_path.

    Return a list: the ranked pairs last appended to it are what ultrafeedback.load_ranked_pairs serves.
    """
    settings = audit_dpo.panel.config
    for name in ("NEW_ANSWERS", "LABELS"):
        monkeypatch.setattr(settings, name, tmp_path / name.lower())
    monkeypatch.setattr(config, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(settings, "ANSWERS", tmp_path / "panel.parquet")
    monkeypatch.setattr(settings, "TABLES", {name: tmp_path / name for name in settings.TABLES})
    pq.write_table(audit_dpo.panel.judge.TABLE.empty_table(), settings.ANSWERS)
    settings.LABELS.mkdir()
    for author in settings.AUTHORS:
        (settings.LABELS / f"{author}.csv").write_text("id,instruction,response_A,response_B,label\n")
    served = []
    monkeypatch.setattr(ultrafeedback, "load_ranked_pairs", lambda: served[-1])
    return served
