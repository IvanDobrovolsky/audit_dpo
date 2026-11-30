"""The judge calls: built from a run's benchmark replies and the pinned inputs, keyed, and read back from their logs."""

import json
import logging
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, ConfigDict, JsonValue

import audit_dpo.config
from audit_dpo import openrouter, sampling
from audit_dpo.eval import alpaca_eval, arena_hard, config, mt_bench

logger = logging.getLogger(__name__)

COUNTS = {"alpaca_eval": 805, "mt_bench": 80, "arena_hard": 500}  # the items each judged benchmark has
LATER = "arena_hard"  # generated and judged after the others (docs/plan.md Step 6), so a run may not have it yet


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
    """Return a run's log for one judge under a runs folder: eval/<judge>/<model>_<arm>_seed<k>.jsonl, or smoke.jsonl."""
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
    """Return a run's judged items by benchmark; stop unless each has all its items (LATER may have none), answered."""
    rows = [Generation.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    by_benchmark = {name: [r for r in rows if r.benchmark == name] for name in COUNTS}
    counts = {name: len(items) for name, items in by_benchmark.items()}
    answered = all(len(r.responses) == len(r.turns) == len(r.finish_reasons) for r in rows)
    if counts not in (COUNTS, COUNTS | {LATER: 0}) or not answered:
        raise SystemExit(f"jobs: {path} lacks items or replies; expected {COUNTS}, or no {LATER} yet")
    if not counts[LATER]:
        logger.warning("%s not generated yet in %s, so only the other benchmarks are judged", LATER, path)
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


def pulled(root: Path) -> dict[str, dict[str, list[Generation]]]:
    """Return the replies of every run under a runs folder, by model/arm/seed."""
    paths = {
        f"{model}/{arm}/seed{seed}": generations_path(root, model, arm, seed)
        for model in audit_dpo.config.TRAINED_MODELS
        for arm in audit_dpo.config.ARMS
        for seed in audit_dpo.config.SEEDS
    }
    return {run: read_generations(path) for run, path in paths.items() if path.exists()}


def pulled_runs(root: Path) -> dict[str, list[Job]]:
    """Return the judge calls of every run under a runs folder, by model/arm/seed."""
    return {run: jobs(generations) for run, generations in pulled(root).items()}


def stand_in(reply: str) -> dict[str, list[Generation]]:
    """Return the pinned prompts with every reply set to one text, to bound costs before any reply exists."""
    reference = pd.read_json(audit_dpo.config.INPUTS["alpaca_eval_reference"].path)
    alpaca = [
        Generation(
            benchmark="alpaca_eval",
            prompt_id=f"alpaca_{i:04d}",
            category=r.dataset,
            turns=[r.instruction],
            responses=[reply],
            finish_reasons=["length"],
        )
        for i, r in enumerate(reference.itertuples())
    ]
    mt = [
        Generation(
            benchmark="mt_bench",
            prompt_id=f"mt_{q['question_id']}",
            category=q["category"],
            turns=q["turns"],
            responses=[reply, reply],
            finish_reasons=["length", "length"],
        )
        for q in pinned_lines("mt_bench_questions")
    ]
    arena = [
        Generation(
            benchmark="arena_hard",
            prompt_id=q.question_id,
            category=q.cluster,
            turns=q.turns,
            responses=[reply],
            finish_reasons=["length"],
        )
        for q in arena_hard_questions().itertuples()
    ]
    return {"alpaca_eval": alpaca, "mt_bench": mt, "arena_hard": arena}
