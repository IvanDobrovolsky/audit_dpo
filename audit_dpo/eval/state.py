"""Log where each model's runs stand, from runs/ and the pins, and the one command that does its next step."""

import json
import logging
import sys
from pathlib import Path

from pydantic import BaseModel, JsonValue

import audit_dpo.config
import audit_dpo.log
from audit_dpo.eval import config, jobs, judge, publish
from audit_dpo.train import host

logger = logging.getLogger(__name__)

HOST = "HOST=root@<address>:<port>"  # the rented GPU host's SSH address, which only its renter knows


class State(BaseModel):
    """Where one model's runs stand."""

    model: str
    missing: list[str]  # the arms whose replies are not in runs/
    owed: dict[str, int]  # the calls each judge not retired is owed for the pulled runs
    arena_hard: list[str]  # the runs that answered Arena-Hard-Auto
    unpinned: list[str]  # the runs whose summary names a DPO checkpoint pins.json lacks or pins otherwise
    unpublished: list[str]  # the files publish.py uploads that the pinned eval revision lacks or holds less of


def summaries(model: str) -> dict[str, list[dict[str, JsonValue]]]:
    """Return each run's generation summaries in runs/: its own and, if generated apart, its Arena-Hard session's."""
    root, found = audit_dpo.config.RUNS_DIR, {}
    for run, parts in jobs.expected_runs().items():
        if parts[0] == model:
            paths = [root / run / name for name in jobs.RUN_FILES[1:]]
            found[run] = [json.loads(path.read_text(encoding="utf-8")) for path in paths if path.exists()]
    return found


def unpinned(model: str, found: dict[str, list[dict[str, JsonValue]]]) -> list[str]:
    """Return the DPO runs whose summary names another checkpoint than the pinned one, or one not pinned."""
    pinned = audit_dpo.config.PINS.checkpoints.get(model, {})
    dpo = {run: items for run, items in found.items() if run.split("/")[1] in audit_dpo.config.TRAINING_SETS}
    return [run for run, items in dpo.items() if any(s["revision"] != pinned.get(run.split("/")[1]) for s in items)]


def model_of(path: str) -> str:
    """Return the model a file under runs/ belongs to: its first folder, or a judge log's name's first part."""
    first = path.split("/")[0]
    return Path(path).name.split("_")[0] if first == "eval" else first


def unpublished(runs: list[str]) -> list[str]:
    """Return the files under runs/ publish.py uploads that the pinned eval revision lacks or holds the start of."""
    root, pinned = audit_dpo.config.RUNS_DIR, audit_dpo.config.REVISIONS[publish.REPO].folder
    paths = publish.run_files(runs) + publish.loss_files() + publish.eval_files()
    names = [path.relative_to(root).as_posix() for path in paths]
    # check_extends_pinned has found each file to start with its pinned copy, so a file no longer than it is the same
    return [n for n in names if not (pinned / n).is_file() or (pinned / n).stat().st_size < (root / n).stat().st_size]


def state(model: str, pulled: dict[str, list[jobs.Job]], files: list[str]) -> State:
    """Return where a model's runs stand, given every pulled run's calls and the files not published."""
    root, found = audit_dpo.config.RUNS_DIR, summaries(model)
    mine = {run: calls for run, calls in pulled.items() if run in found}
    owed = {
        name: sum(judge.counts(calls, name, jobs.read_calls(root, run, name))["to_send"] for run, calls in mine.items())
        for name in judge.sent_judges()
    }
    return State(
        model=model,
        missing=[run.split("/")[1] for run in found if run not in pulled],
        owed=owed,
        arena_hard=[run for run, items in found.items() if any(jobs.NOT_RUN in s["benchmarks"] for s in items)],
        unpinned=unpinned(model, found),
        unpublished=[name for name in files if model_of(name) == model],
    )


def arena_hard_step(found: State, waits: list[str]) -> str:
    """Return a model's next step once its other work is done: Arena-Hard-Auto's turn, or nothing left."""
    if not found.arena_hard or found.model in config.ARENA_HARD_MODELS:
        return "nothing left"
    if waits:
        return f"none for now: its Arena-Hard-Auto waits for {len(waits)} items"
    return (
        f"the team's decision: add {found.model} to ARENA_HARD_MODELS in audit_dpo/eval/config.py, "
        f"then make pipeline MODEL={found.model} PAY=True"
    )


def train_step(model: str, missing: list[str]) -> str:
    """Return the command that gives a model's runs their replies: train them, or answer with the published ones."""
    settings, replies = host.gpu_settings(model), f"{model}-replies"
    if replies in settings.MODELS and set(missing) <= set(audit_dpo.config.PINS.checkpoints.get(model, {})):
        gpu = "GPU of more than 80 GB"  # 8B's longest Arena-Hard-Auto batch comes too close to 80 GB
        return f"rent a host with one {gpu}, then make pipeline MODEL={model} {HOST} CONFIG={replies} PAY=True"
    whole = len(missing) == len(audit_dpo.config.MODEL_ARMS[model])
    methods = "" if whole else f' METHODS="{" ".join(missing)}"'
    pay = " PAY=True" if "generate" in (settings.STAGES if whole else settings.ARM_STAGES) else ""  # replies to judge
    gpu = settings.DPO_GPU
    return f"rent a host with one {gpu}, then make pipeline MODEL={model} {HOST} CONFIG={model}{methods}{pay}"


def next_step(found: State, waits: list[str]) -> str:
    """Return the command that does a model's next step: train, pay the judges, pin, publish, then Arena-Hard-Auto."""
    model = found.model
    if found.missing:
        return train_step(model, found.missing)
    if sum(found.owed.values()):
        return f"make pipeline MODEL={model} PAY=True"
    if found.unpinned:
        return f"make pipeline MODEL={model}, which pins each run's checkpoint from its summary"
    if found.unpublished:
        return f"make pipeline MODEL={model} PUBLISH=True"
    return arena_hard_step(found, waits)


def log_state(found: State) -> None:
    """Log a model's replies, calls owed, Arena-Hard-Auto, pins and files not published."""
    arms, model = audit_dpo.config.MODEL_ARMS[found.model], found.model
    none = f"; none for {', '.join(found.missing)}" if found.missing else ""
    logger.info("%s replies: %s of %s runs%s", model, len(arms) - len(found.missing), len(arms), none)
    logger.info("%s calls owed: %s", model, ", ".join(f"{name} {n:,}" for name, n in found.owed.items()))
    switch = "on" if model in config.ARENA_HARD_MODELS else "off"
    logger.info("%s Arena-Hard-Auto: %s, answered by %s of %s runs", model, switch, len(found.arena_hard), len(arms))
    if found.unpinned:
        logger.warning("%s checkpoints not as pinned in %s: %s", model, audit_dpo.config.PINS_FILE, found.unpinned)
    logger.info("%s files not published: %s", model, len(found.unpublished))


def overview(models: tuple[str, ...]) -> dict[str, tuple[State, list[str]]]:
    """Return each model's state, from runs/ and the pins, and what its Arena-Hard-Auto, judged last, waits for."""
    root = audit_dpo.config.RUNS_DIR
    jobs.check_extends_pinned(root)
    pulled = {run: jobs.jobs(items) for run, items in jobs.pulled(root).items()}
    files = unpublished(list(pulled))
    return {model: (state(model, pulled, files), judge.arena_hard_waits(pulled, model)) for model in models}


def main(models: tuple[str, ...] = ()) -> dict[str, str]:
    """Log the state and next step of the models named (state.py qwen3-0.6b), or of every model; return the steps."""
    if unknown := sorted(set(models) - set(audit_dpo.config.MODEL_ARMS)):
        raise SystemExit(f"state: no model {unknown}; name any of {', '.join(audit_dpo.config.MODEL_ARMS)}")
    if 0 < len(config.ARENA_HARD_MODELS) < len(audit_dpo.config.TRAINED_MODELS):
        logger.warning("Arena-Hard-Auto judges only %s: every model gets the same benchmarks", config.ARENA_HARD_MODELS)
    steps = {}
    for model, (found, waits) in overview(models or audit_dpo.config.TRAINED_MODELS).items():
        log_state(found)
        logger.info("%s Arena-Hard-Auto, judged last, waits for: %s", model, "; ".join(waits) or "nothing")
        steps[model] = next_step(found, waits)
        logger.info("%s next: %s", model, steps[model])
    return steps


if __name__ == "__main__":
    audit_dpo.log.setup()
    main(tuple(sys.argv[1:]))
