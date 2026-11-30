"""Shared test setup: no network, the repo's log lines captured, and data tests skipped without the pinned downloads."""

import logging
import socket

import pyarrow.parquet as pq
import pytest

import audit_dpo.log
import audit_dpo.panel.config
import audit_dpo.panel.judge
from audit_dpo import config, ultrafeedback

REV = "0123456789abcdef0123456789abcdef01234567"  # a commit id for fake pins


def refuse_connection(*args, **kwargs):
    raise AssertionError("a test tried to open a network connection")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Block socket.connect and socket.create_connection in every test."""
    monkeypatch.setattr(socket.socket, "connect", refuse_connection)
    monkeypatch.setattr(socket, "create_connection", refuse_connection)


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
def exp1(tmp_path, monkeypatch):
    """Point the panel at an empty published table, no logged answers and header-only label files in tmp_path.

    Return a list: the ranked pairs last appended to it are what ultrafeedback.load_ranked_pairs serves.
    """
    e1 = audit_dpo.panel.config
    for name in ("NEW_ANSWERS", "LABELS"):
        monkeypatch.setattr(e1, name, tmp_path / name.lower())
    monkeypatch.setattr(config, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(e1, "ANSWERS", tmp_path / "panel.parquet")
    monkeypatch.setattr(e1, "TABLES", {name: tmp_path / name for name in e1.TABLES})
    pq.write_table(audit_dpo.panel.judge.TABLE.empty_table(), e1.ANSWERS)
    e1.LABELS.mkdir()
    for author in e1.AUTHORS:
        (e1.LABELS / f"{author}.csv").write_text("id,instruction,response_A,response_B,label\n")
    served = []
    monkeypatch.setattr(ultrafeedback, "load_ranked_pairs", lambda: served[-1])
    return served
