"""Run one model's stages on the GPU host: python run_all.py qwen3-0.6b, or qwen3-1.7b (see config.MODELS)."""

import logging
import subprocess
import sys
from pathlib import Path

import common
import config

logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent


def _run_stage(script: str) -> None:
    """Run one stage as a fresh Python subprocess so each stage gets clean GPU memory and fresh module imports."""
    subprocess.run([sys.executable, "-u", str(HERE / script), config.MODEL_SLUG], check=True)


def main() -> None:
    """Run each stage in config.STAGES in order, each skipping its finished runs; SFT is skipped if one is published."""
    logger.info("run_all: %s, stages %s", config.MODEL_SLUG, ", ".join(config.STAGES))
    for stage in config.STAGES:
        if stage in ("sft", "publish_sft") and config.SFT_MODEL_REPO:
            logger.info("using published SFT checkpoint %s@%s", config.SFT_MODEL_REPO, config.SFT_MODEL_REVISION)
            continue
        _run_stage(f"{stage}.py")
    logger.info("run_all: stages %s complete", ", ".join(config.STAGES))


if __name__ == "__main__":
    common.setup_logging()
    main()
