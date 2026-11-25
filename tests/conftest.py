"""Shared test setup: no test can open a network connection, and data tests skip without the pinned downloads."""

import socket

import pytest

import experiment_01_judge_panel.config
from audit_dpo import config, ultrafeedback

REV = "0123456789abcdef0123456789abcdef01234567"  # a commit id for fake pins


def refuse_connection(*args, **kwargs):
    raise AssertionError("a test tried to open a network connection")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Block socket.connect and socket.create_connection in every test."""
    monkeypatch.setattr(socket.socket, "connect", refuse_connection)
    monkeypatch.setattr(socket, "create_connection", refuse_connection)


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
    """Point Experiment 1 at empty answers files and header-only label files in tmp_path, as committed.

    Return a list: the ranked pairs last appended to it are what ultrafeedback.load_ranked_pairs serves.
    """
    e1 = experiment_01_judge_panel.config
    for name in ("ANSWERS", "LABELS", "RESULTS"):
        monkeypatch.setattr(e1, name, tmp_path / name.lower())
    e1.ANSWERS.mkdir()
    e1.LABELS.mkdir()
    for judge in e1.JUDGES:
        (e1.ANSWERS / f"{judge}.jsonl").write_text("")
    for author in e1.AUTHORS:
        (e1.LABELS / f"{author}.csv").write_text("id,instruction,response_A,response_B,label\n")
    served = []
    monkeypatch.setattr(ultrafeedback, "load_ranked_pairs", lambda: served[-1])
    return served
