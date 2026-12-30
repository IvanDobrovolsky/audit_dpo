"""The judge calls: built from a run's benchmark replies and the pinned inputs, keyed, and read back from their logs."""

import json
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, ConfigDict, JsonValue

import audit_dpo.config
import audit_dpo.train.config
from audit_dpo import openrouter, sampling
from audit_dpo.eval import alpaca_eval, arena_hard, config, mt_bench

COUNTS = {"alpaca_eval": 805, "mt_bench": 80, "arena_hard": 500}  # the items each judged benchmark has
RUN_FILES = ("generations.jsonl", "gen_summary.json", "gen_summary_arena_hard.json")  # a run's published files
# The benchmark a run may lack: Arena-Hard-Auto, judged only for config.ARENA_HARD_MODELS (docs/overview.md, Next steps).
NOT_RUN = "arena_hard"


class Generation(BaseModel):
    """One benchmark item as generate.py writes it: its prompts, the model's replies and how each reply ended."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    benchmark: str
    prompt_id: str
    category: str
    turns: list[str]
    responses: list[str]
    finish_reasons: list[str]
    response_tokens: list[int] = []  # the reply's tokens; a stand-in has none
    special_tokens: list[int] = []  # per turn, how many special tokens decoding removed; a stand-in has none


class Job(BaseModel):
    """One call to judge, a reply's turn or an Arena-Hard game (turn 1 or 2), or AlpacaEval's tie that needs none."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    benchmark: str
    prompt_id: str
    turn: int
    messages: list[dict[str, str]]
    unjudged: float | None = None


# One call: a benchmark item's turn and what reaches the judge: a new reply or new judge settings are judged again,
# a new price cap or route is not.
KEYS = ["benchmark", "prompt_id", "turn", "request"]
FIELDS = [*KEYS, *openrouter.ScoredAttempt.model_fields]
Last = dict[tuple[str, str, int, str], dict[str, JsonValue]]  # each call's last logged attempt, by its key


def key(job: Job, judge: str) -> tuple[str, str, int, str]:
    """Return a call's key: its benchmark, prompt id, turn and a fingerprint of the request fields the judge reads."""
    pin = config.BENCHMARK_JUDGES[job.benchmark][judge]
    asked = {"model": pin.model, "messages": job.messages, "max_tokens": pin.max_tokens, **pin.sampling, **pin.options}
    return job.benchmark, job.prompt_id, job.turn, sampling.hash_hex("judge request", json.dumps(asked, sort_keys=True))


def log_path(root: Path, run: str, judge: str) -> Path:
    """Return a run's log for one judge under a runs folder: eval/<judge>/<model>_<arm>_seed<k>.jsonl."""
    return root / "eval" / judge / f"{run.replace('/', '_')}.jsonl"


def read_calls(root: Path, run: str, judge: str) -> pd.DataFrame:
    """Return every logged attempt of a run's calls to a judge, oldest first."""
    return pd.DataFrame(openrouter.read_lines(log_path(root, run, judge)), columns=FIELDS)


def last_attempts(calls: pd.DataFrame) -> Last:
    """Return each call's last logged attempt, by its key."""
    return {tuple(r[k] for k in KEYS): r for r in calls.to_dict("records")}


def state(job: Job, judge: str, last: Last) -> tuple[str, dict[str, JsonValue] | None]:
    """Return where a call stands, "unjudged", "to_send", or its last attempt's status, and that attempt."""
    if job.unjudged is not None:
        return "unjudged", None
    line = last.get(key(job, judge))
    return ("to_send", None) if line is None else (str(line["status"]), line)


def generations_path(root: Path, model: str, arm: str, seed: int) -> Path:
    """Return where a run's replies are under a runs folder: <model>/<arm>/seed<k>/generations.jsonl."""
    return root / model / arm / f"seed{seed}" / "generations.jsonl"


def read_generations(path: Path) -> dict[str, list[Generation]]:
    """Return a run's judged items by benchmark; stop unless each has all its items (NOT_RUN may have none), answered."""
    lines = path.read_text(encoding="utf-8").split("\n")  # not splitlines(), which splits at a U+2028 inside a reply
    rows = [Generation.model_validate_json(line) for line in lines if line]
    by_benchmark = {name: [r for r in rows if r.benchmark == name] for name in COUNTS}
    counts = {name: len(items) for name, items in by_benchmark.items()}
    answered = all(len(r.responses) == len(r.turns) == len(r.finish_reasons) for r in rows)
    if counts not in (COUNTS, COUNTS | {NOT_RUN: 0}) or not answered:
        raise SystemExit(f"jobs: {path} lacks items or replies; expected {COUNTS}, or no {NOT_RUN}")
    return by_benchmark


def alpaca_eval_jobs(items: list[Generation]) -> list[Job]:
    """Return AlpacaEval's 805 judge calls, in its order; stop if an instruction is not the pinned one at its index."""
    reference = pd.read_json(audit_dpo.config.INPUTS["alpaca_eval_reference"].path)
    template = audit_dpo.config.RAW_INPUTS["alpaca_eval_prompt"].path.read_text(encoding="utf-8")
    jobs = []
    for i, (item, ref) in enumerate(zip(items, reference.itertuples(), strict=True)):
        if item.prompt_id != f"alpaca_{i:04d}" or item.turns[0] != ref.instruction:
            raise SystemExit(f"jobs: {item.prompt_id} is not AlpacaEval's instruction {i}")
        tie = alpaca_eval.unjudged(ref.output, item.responses[0])
        sent = [] if tie else alpaca_eval.messages(template, ref.instruction, ref.output, item.responses[0])
        jobs.append(Job(benchmark="alpaca_eval", prompt_id=item.prompt_id, turn=1, messages=sent, unjudged=tie))
    return jobs


def pinned_lines(name: str) -> list[dict[str, JsonValue]]:
    """Return a pinned JSON-lines file's lines."""
    text = audit_dpo.config.RAW_INPUTS[name].path.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def mt_bench_jobs(items: list[Generation]) -> list[Job]:
    """Return MT-Bench's 160 judge calls, two turns per question; stop if a question is not the pinned one."""
    prompts = mt_bench.judge_prompts(audit_dpo.config.RAW_INPUTS["mt_bench_prompts"].path.read_text("utf-8"))
    questions = {f"mt_{q['question_id']}": q for q in pinned_lines("mt_bench_questions")}
    references = {f"mt_{r['question_id']}": r["choices"][0]["turns"] for r in pinned_lines("mt_bench_reference")}
    if sorted(item.prompt_id for item in items) != sorted(questions):  # each pinned question once
        raise SystemExit("jobs: the MT-Bench items are not the 80 pinned questions, each once")
    jobs = []
    for item in items:
        question = questions[item.prompt_id]
        if (question.get("turns"), question.get("category")) != (item.turns, item.category):
            raise SystemExit(f"jobs: {item.prompt_id} is not the pinned MT-Bench question")
        for turn in (1, 2):
            reference = references.get(item.prompt_id)
            sent = mt_bench.messages(prompts, item.category, turn, item.turns, item.responses, reference)
            jobs.append(Job(benchmark="mt_bench", prompt_id=item.prompt_id, turn=turn, messages=sent))
    return jobs


def arena_hard_questions() -> pd.DataFrame:
    """Return Arena-Hard's 500 questions in the pinned order, as generate.py reads them: id, cluster, turns' text."""
    table = pd.read_parquet(audit_dpo.config.INPUTS["arena_hard_questions"].path)
    return table.assign(turns=[[str(turn["content"]) for turn in turns] for turns in table.turns])


def arena_hard_jobs(items: list[Generation]) -> list[Job]:
    """Return Arena-Hard's 1,000 judge calls, both games of each question in the pinned order; none if not generated."""
    if not items:
        return []
    text = audit_dpo.config.RAW_INPUTS["arena_hard_judge_config"].path.read_text(encoding="utf-8")
    settings = arena_hard.judge_config(text)
    baseline = {a["question_id"]: a["choices"][0]["turns"][0]["content"] for a in pinned_lines("arena_hard_baseline")}
    questions, by_id = arena_hard_questions(), {item.prompt_id: item for item in items}
    if sorted(item.prompt_id for item in items) != sorted(questions.question_id):  # each pinned question once
        raise SystemExit("jobs: the Arena-Hard items are not the 500 pinned questions, each once")
    jobs = []
    for question in questions.itertuples():
        item = by_id[question.question_id]
        if item.turns != question.turns:
            raise SystemExit(f"jobs: {item.prompt_id} is not the pinned Arena-Hard question")
        for game in (1, 2):
            sent = arena_hard.messages(settings, item.turns[0], baseline[item.prompt_id], item.responses[0], game)
            jobs.append(Job(benchmark="arena_hard", prompt_id=item.prompt_id, turn=game, messages=sent))
    return jobs


def follow_up(job: Job, judgment: str) -> Job:
    """Return the second attempt at an Arena-Hard game whose first judgment had no label (gen_judgment.py:96-114)."""
    return job.model_copy(update={"messages": arena_hard.continued(job.messages, judgment)})


def follow_ups(run_jobs: list[Job], judge: str, last: Last) -> list[Job]:
    """Return the second attempts the Arena-Hard games need: those whose first judgment, answered, has no label."""
    found = []
    for job in [job for job in run_jobs if job.benchmark == "arena_hard"]:
        status, line = state(job, judge, last)
        if status == "ok" and arena_hard.verdict(arena_hard.joined([str(line["text"])]))[1]:
            found.append(follow_up(job, str(line["text"])))
    return found


def judgment(job: Job, judge: str, last: Last) -> tuple[str, str | None, list[dict[str, JsonValue]]]:
    """Return an Arena-Hard game's state, judgment and attempts: the second joins only a first with no label."""
    status, line = state(job, judge, last)
    if status != "ok":
        return status, None, []
    texts = [str(line["text"])]
    if not arena_hard.verdict(arena_hard.joined(texts))[1]:
        return status, arena_hard.joined(texts), [line]
    status, again = state(follow_up(job, texts[0]), judge, last)
    if status != "ok":
        return status, None, [line]
    return status, arena_hard.joined([*texts, str(again["text"])]), [line, again]


def jobs(generations: dict[str, list[Generation]]) -> list[Job]:
    """Return every first judge call for one run's replies: AlpacaEval's, MT-Bench's, then Arena-Hard's."""
    return (
        alpaca_eval_jobs(generations["alpaca_eval"])
        + mt_bench_jobs(generations["mt_bench"])
        + arena_hard_jobs(generations["arena_hard"])
    )


def expected_runs() -> dict[str, tuple[str, str, int]]:
    """Return every run the models have, model/arm/seed, with its model, arm and seed."""
    return {
        f"{model}/{arm}/seed{seed}": (model, arm, seed)
        for model, arms in audit_dpo.config.MODEL_ARMS.items()
        for arm in arms
        for seed in audit_dpo.config.SEEDS
    }


def pulled(root: Path) -> dict[str, dict[str, list[Generation]]]:
    """Return the replies of every run under a runs folder, by model/arm/seed; Arena-Hard's where it is judged."""
    paths = {run: generations_path(root, *parts) for run, parts in expected_runs().items()}
    found = {run: read_generations(path) for run, path in paths.items() if path.exists()}
    judged = {run: run.split("/")[0] in config.ARENA_HARD_MODELS for run in found}  # the others' are left out
    return {run: items if judged[run] else items | {NOT_RUN: []} for run, items in found.items()}


def pulled_runs(root: Path) -> dict[str, list[Job]]:
    """Return the judge calls of every run under a runs folder, by model/arm/seed."""
    return {run: jobs(generations) for run, generations in pulled(root).items()}


def published_files(pinned: Path, run: str) -> list[Path]:
    """Return a pinned run's replies, generation summary and judge logs, relative to the pinned revision's folder."""
    paths = [pinned / run / name for name in RUN_FILES]
    paths += [log_path(pinned, run, judge) for judge in config.JUDGES]
    return [path.relative_to(pinned) for path in paths if path.exists()]


def starts_as(path: Path, pinned: Path) -> bool:
    """Return whether a file exists and starts with its pinned copy's bytes."""
    return path.exists() and path.read_bytes().startswith(pinned.read_bytes())


def loss_files() -> list[Path]:
    """Return each trained model's per-pair loss files that the agreement with Selective DPO reads, under runs/."""
    losses = audit_dpo.train.config.PER_PAIR_LOSSES.values()
    return [Path(model) / relative for model in audit_dpo.config.TRAINED_MODELS for relative in losses]


def pinned_runs(pinned: Path) -> list[str]:
    """Return the runs, model/arm/seed, of a pinned eval revision's folder."""
    return [path.parent.relative_to(pinned).as_posix() for path in sorted(pinned.glob("*/*/seed*/generations.jsonl"))]


def check_extends_pinned(root: Path) -> None:
    """Stop unless each pinned eval file under root, and all of a pulled run's, starts with its published bytes."""
    pinned = audit_dpo.config.REVISIONS["eval"].folder
    if not pinned.exists():
        raise SystemExit(f"jobs: the pinned eval revision is not in {pinned}; run make data first")
    runs = pinned_runs(pinned)
    pulled = {run for run in runs if (root / run / "generations.jsonl").exists()}
    # A run not pulled is not judged, but publish.py uploads every log under root: a file of it found there is checked.
    files = [path for run in runs for path in published_files(pinned, run) if run in pulled or (root / path).exists()]
    if changed := [path.as_posix() for path in files if not starts_as(root / path, pinned / path)]:
        raise SystemExit(
            f"jobs: these files under {root} are not as published in {pinned}, unchanged or with lines added after: "
            f"{changed}; copy them back from there, as a changed reply or a lost log line would be judged again "
            "(paid) and replace published results"
        )
