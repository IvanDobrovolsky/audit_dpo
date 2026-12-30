"""Write the pins file: each new run's DPO checkpoint after a GPU run, and the eval revision after a publish."""

import json
import logging

from audit_dpo import config

logger = logging.getLogger(__name__)


def read() -> config.Pins:
    """Return the pins as the file holds them now."""
    return config.Pins.model_validate_json(config.PINS_FILE.read_text(encoding="utf-8"))


def write(pins: config.Pins) -> None:
    """Write the pins file in the repo's JSON layout."""
    text = json.dumps(pins.model_dump(), indent=1, ensure_ascii=False) + "\n"
    config.PINS_FILE.write_text(text, encoding="utf-8", newline="\n")


def pin_checkpoints(found: dict[str, dict[str, str]]) -> list[str]:
    """Pin the checkpoints found, model -> method -> commit, not pinned yet; stop if one differs; return those added."""
    pins = read()
    pinned = {model: pins.checkpoints.get(model, {}) for model in found}
    if differ := [f"{m}/{a}" for m, arms in found.items() for a, c in arms.items() if pinned[m].get(a, c) != c]:
        raise SystemExit(f"pins: {differ} answered with another checkpoint than the one pinned in {config.PINS_FILE}")
    added = [f"{m}/{a}" for m, arms in found.items() for a in arms if a not in pinned[m]]
    if added:
        checkpoints = pins.checkpoints | {model: pinned[model] | arms for model, arms in found.items()}
        write(config.Pins(eval=pins.eval, checkpoints=checkpoints))
        logger.info("pins: pinned the checkpoints of %s in %s", ", ".join(added), config.PINS_FILE)
    return added


def pin_eval(commit: str) -> None:
    """Pin a published eval revision."""
    pins = read()
    write(config.Pins(eval=commit, checkpoints=pins.checkpoints))
    logger.info("pins: pinned the eval revision %s in %s", commit, config.PINS_FILE)
