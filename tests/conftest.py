"""Shared test setup: no test can open a network connection, and data tests skip without the pinned downloads."""

import socket

import pytest

import experiment_01_judge_panel.config
from audit_dpo import config, ultrafeedback


def refuse_connection(*args, **kwargs):
    raise AssertionError("a test tried to open a network connection")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Block socket.connect and socket.create_connection in every test."""
    monkeypatch.setattr(socket.socket, "connect", refuse_connection)
    monkeypatch.setattr(socket, "create_connection", refuse_connection)


def pinned_data_present():
    """Return whether UF-binarized, the selector and the raw UltraFeedback files are downloaded."""
    try:
        ultrafeedback.raw_paths()
    except FileNotFoundError:
        return False
    return all(config.input_path(name).exists() for name in ("uf_binarized", "selector"))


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
def runs(tmp_path, monkeypatch):
    """Point Experiment 1's folders at tmp_path and serve the ranked pairs last appended to the returned list."""
    for name in ("PANEL_DIR", "AUDIT_DIR", "WORDING_DIR", "RESULTS"):
        monkeypatch.setattr(experiment_01_judge_panel.config, name, tmp_path / name.lower())
    served = []
    monkeypatch.setattr(ultrafeedback, "load_ranked_pairs", lambda: served[-1])
    return served
