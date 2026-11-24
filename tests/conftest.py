"""Shared test setup: no test can open a network connection, and data tests skip without the pinned downloads."""

import socket

import pytest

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
