"""Experiment 1's judge panel: prompts, requests, OpenRouter calls, scoring and the author audit."""

from __future__ import annotations

from pathlib import Path

from audit_dpo import constants
from audit_dpo.hashspec import JSON, file_sha256

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"


def load_config() -> dict[str, JSON]:
    """Return the parsed ``config.yaml``; the result is cached, so treat it as read-only."""
    return constants.load_yaml(CONFIG_PATH)


def config_sha256() -> str:
    """Return the SHA-256 of ``config.yaml``."""
    return file_sha256(CONFIG_PATH)
