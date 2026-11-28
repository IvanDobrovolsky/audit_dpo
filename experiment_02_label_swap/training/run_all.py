"""Single entry point on the GPU host: run SFT, all DPO arms, and optional 2-fold hardness scoring."""

import logging

import common
import config
import dpo
import sft
import two_fold_hardness

logger = logging.getLogger(__name__)


def main() -> None:
    """Execute SFT, then all DPO arms, then optional 2-fold hardness scoring (skipping completed runs)."""
    if not config.SFT_MODEL_REPO:
        sft.main()
    else:
        logger.info("using published SFT checkpoint %s@%s", config.SFT_MODEL_REPO, config.SFT_MODEL_REVISION)
    dpo.main()
    if config.RUN_TWO_FOLD_HARDNESS:
        two_fold_hardness.main()
    logger.info("run_all: all requested Experiment 2 training stages complete")


if __name__ == "__main__":
    common.setup_logging()
    main()
