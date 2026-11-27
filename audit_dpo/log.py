"""Log the repo's lines to stdout as "time module message"; every script calls setup() when it starts."""

import logging
import sys

OURS = (
    "__main__",
    "audit_dpo",
    "experiment_01_judge_panel",
    "experiment_02_label_swap",
    "experiment_03_length_vs_hardness",
)


def setup() -> None:
    """Show this repo's INFO lines and only the warnings of libraries such as httpx, which logs every request."""
    logging.basicConfig(
        level=logging.WARNING, format="%(asctime)s %(module)-12s %(message)s", datefmt="%H:%M:%S", stream=sys.stdout
    )
    for name in OURS:
        logging.getLogger(name).setLevel(logging.INFO)
