"""Recompute every file in results/ from the answers and label files and compare it byte for byte; no key, no call."""

import sys

from experiment_01_judge_panel import config, score, wording


def main() -> int:
    """Print [same] or [differs] for each recomputed results file; return 0 if all match or none is written yet."""
    if not (config.RESULTS / "q1.json").exists():
        print("experiment 1: no results yet")
        return 0
    files = score.result_files() | (wording.result_files() if (config.RESULTS / "wording.json").exists() else {})
    written = {path.name: path.read_bytes() for path in config.RESULTS.iterdir()}
    differ = [name for name, text in files.items() if written.get(name) != text.encode("utf-8")]
    for name in files:
        print(f"[{'differs' if name in differ else 'same'}] experiment_01_judge_panel/results/{name}")
    return int(bool(differ))


if __name__ == "__main__":
    sys.exit(main())
