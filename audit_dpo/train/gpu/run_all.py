"""Run one model's stages on the GPU host (run_all.py qwen3-1.7b), or only the arms named after it (see config.py)."""

import logging
import subprocess
import sys
from pathlib import Path

import common
import config

logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent


def _run_stage(script: str, arms: list[str]) -> None:
    """Run one stage as a fresh Python subprocess so each stage gets clean GPU memory and fresh module imports."""
    # The configuration's name, not its slug: the slug would load the base configuration of the model.
    subprocess.run([sys.executable, "-u", str(HERE / script), config.MODEL_NAME, *arms], check=True)


def main() -> None:
    """Run each stage in order, each skipping its finished runs; SFT and its upload are skipped if one is pinned."""
    arms = [arg for arg in sys.argv[1:] if arg not in config.MODELS]
    stages = config.ARM_STAGES if arms else config.STAGES
    logger.info("run_all: %s %s, stages %s", config.MODEL_NAME, " ".join(arms), ", ".join(stages))
    for stage in stages:
        if stage in ("sft", "publish_sft") and config.SFT_MODEL_REPO:
            logger.info("using published SFT checkpoint %s@%s", config.SFT_MODEL_REPO, config.SFT_MODEL_REVISION)
            continue
        _run_stage(f"{stage}.py", arms)
    logger.info("run_all: stages %s complete", ", ".join(stages))


if __name__ == "__main__":
    common.setup_logging()
    main()
