"""Single entry point on the GPU host: run SFT, all DPO arms, and optional 2-fold hardness scoring."""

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
    subprocess.run([sys.executable, "-u", str(HERE / script)], check=True)


def main() -> None:
    """Execute SFT, then all DPO arms, then optional 2-fold hardness scoring (skipping completed runs)."""
    if not config.SFT_MODEL_REPO:
        _run_stage("sft.py")
    else:
        logger.info("using published SFT checkpoint %s@%s", config.SFT_MODEL_REPO, config.SFT_MODEL_REVISION)
    _run_stage("dpo.py")
    if config.RUN_TWO_FOLD_HARDNESS:
        _run_stage("two_fold_hardness.py")
    _run_stage("generate.py")
    logger.info("run_all: all requested Experiment 2 training and generation stages complete")


if __name__ == "__main__":
    common.setup_logging()
    main()
