"""Copy into runs/ the pinned eval revision's files it lacks or has only the start of: replies, logs and losses."""

import logging
import shutil
from pathlib import Path

import audit_dpo.config
import audit_dpo.log
from audit_dpo.eval import jobs

logger = logging.getLogger(__name__)


def behind(path: Path, pinned: Path) -> bool:
    """Return whether a file is absent, or shorter than its pinned copy and its start, so the copy loses nothing."""
    if not path.exists():
        return True
    return path.stat().st_size < pinned.stat().st_size and pinned.read_bytes().startswith(path.read_bytes())


def main() -> list[str]:
    """Copy each pinned run's published files and the per-pair losses into runs/ where behind; return those copied."""
    pinned, root = audit_dpo.config.REVISIONS["eval"].folder, audit_dpo.config.RUNS_DIR
    if not pinned.exists():
        raise SystemExit(f"pull: the pinned eval revision is not in {pinned}; run make data first")
    found = [path for run in jobs.pinned_runs(pinned) for path in jobs.published_files(pinned, run)]
    found += [path for path in jobs.loss_files() if (pinned / path).exists()]  # the agreement analysis reads them
    stale = [path for path in found if behind(root / path, pinned / path)]
    for path in stale:
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(pinned / path, root / path)
    logger.info("pull: copied %s of the pinned runs' files into %s", len(stale), root)
    return [path.as_posix() for path in stale]


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
