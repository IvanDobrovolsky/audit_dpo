"""Tests of pins.py: a new run's checkpoint is pinned, a known one changes nothing, another one stops; the eval pin."""

import sys

import pytest
from pydantic import ValidationError
from training_loader import load_training_module

from audit_dpo import config, pins

NEW = "f" * 40


def test_the_repo_s_file_is_as_the_pipeline_writes_it_and_the_gpu_host_reads_its_checkpoints(pins_copy, monkeypatch):
    text = pins_copy.read_bytes()
    pins.write(pins.read())
    assert pins_copy.read_bytes() == text  # so a pin the pipeline adds changes only its own line
    monkeypatch.setattr(sys, "argv", ["generate.py", "qwen3-0.6b"])
    models = load_training_module("config").MODELS
    for model in config.TRAINED_MODELS:  # an SFT checkpoint the pipeline pinned too, as "sft"; others are in config.py
        pinned = pins.read().checkpoints.get(model, {})
        assert models[model].dpo_model_revisions == {arm: commit for arm, commit in pinned.items() if arm != "sft"}
        assert "sft" not in pinned or models[model].sft_model_revision == pinned["sft"]
    assert set(pins.read().checkpoints) <= set(config.TRAINED_MODELS)


def test_a_new_checkpoint_is_pinned_after_the_others_and_a_known_one_changes_nothing(pins_copy, confirmed_unpinned):
    before = pins.read()
    known = {"qwen3-0.6b": {"full_dpo": before.checkpoints["qwen3-0.6b"]["full_dpo"]}}
    text = pins_copy.read_bytes()
    assert pins.pin_checkpoints(known) == [] and pins_copy.read_bytes() == text
    assert pins.pin_checkpoints(known | {"qwen3-4b": {"full_dpo": NEW}}) == ["qwen3-4b/full_dpo"]
    assert pins.pin_checkpoints({"qwen3-0.6b": {"confirmed_dpo": NEW}}) == ["qwen3-0.6b/confirmed_dpo"]
    after = pins.read()
    assert list(after.checkpoints["qwen3-0.6b"]) == [*before.checkpoints["qwen3-0.6b"], "confirmed_dpo"]
    assert after.checkpoints["qwen3-4b"] == {"full_dpo": NEW}
    assert after.checkpoints["qwen3-1.7b"] == before.checkpoints["qwen3-1.7b"] and after.eval == before.eval


def test_a_run_that_answered_with_another_checkpoint_stops_and_pins_nothing(pins_copy, confirmed_unpinned):
    text = pins_copy.read_bytes()
    with pytest.raises(SystemExit, match=r"\['qwen3-1.7b/full_dpo'\] answered with another checkpoint"):
        pins.pin_checkpoints({"qwen3-0.6b": {"confirmed_dpo": NEW}, "qwen3-1.7b": {"full_dpo": NEW}})
    assert pins_copy.read_bytes() == text


def test_a_published_eval_revision_is_pinned_and_the_checkpoints_kept():
    before = pins.read()
    pins.pin_eval(NEW)
    assert pins.read() == config.Pins(eval=NEW, checkpoints=before.checkpoints)


@pytest.mark.parametrize(
    "found", [{"eval": "main", "checkpoints": {}}, {"eval": NEW, "checkpoints": {"m": {"a": "1"}}}]
)
def test_a_pin_that_is_not_a_commit_id_is_refused(found):
    with pytest.raises(ValidationError):
        config.Pins.model_validate(found)
