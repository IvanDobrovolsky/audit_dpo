"""The judge calls: built from a run's benchmark replies and the pinned inputs, keyed, and read back from their logs."""

import json
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, ConfigDict, JsonValue

import audit_dpo.config
from audit_dpo import openrouter, sampling
from experiment_02_label_swap import config
from experiment_02_label_swap.eval import alpaca_eval, mt_bench_eval

COUNTS = {"alpaca_eval": 805, "mt_bench": 80}  # the items each judged benchmark has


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
    """One reply turn to judge: its messages for the judge, or AlpacaEval's tie when no call is needed."""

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


def key(job: Job, judge: str) -> tuple[str, str, int, str]:
    """Return a call's key: its benchmark, prompt id, turn and a fingerprint of the request fields the judge reads."""
    pin = config.BENCHMARK_JUDGES[job.benchmark][judge]
    asked = {"model": pin.model, "messages": job.messages, "max_tokens": pin.max_tokens, **pin.sampling, **pin.options}
    return job.benchmark, job.prompt_id, job.turn, sampling.hash_hex("judge request", json.dumps(asked, sort_keys=True))


def log_path(run: str, judge: str) -> Path:
    """Return a run's log for one judge: runs/exp2/eval/<judge>/<model>_<arm>_seed<k>.jsonl, or smoke.jsonl."""
    return config.EVAL / judge / f"{run.replace('/', '_')}.jsonl"


def read_calls(run: str, judge: str) -> pd.DataFrame:
    """Return every logged attempt of a run's calls to a judge, oldest first."""
    return pd.DataFrame(openrouter.read_lines(log_path(run, judge)), columns=FIELDS)


def generations_path(model: str, arm: str, seed: int) -> Path:
    """Return where a run's replies land once rsync'd from the GPU host: runs/exp2/<model>/<arm>/seed<k>."""
    return config.RUNS_DIR / model / arm / f"seed{seed}" / "generations.jsonl"


def read_generations(path: Path) -> dict[str, list[Generation]]:
    """Return a run's judged items by benchmark; stop unless each benchmark has all its items, each fully answered."""
    rows = [Generation.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    by_benchmark = {name: [r for r in rows if r.benchmark == name] for name in COUNTS}
    answered = all(len(r.responses) == len(r.turns) == len(r.finish_reasons) for r in rows)
    if {name: len(items) for name, items in by_benchmark.items()} != COUNTS or not answered:
        raise SystemExit(f"jobs: {path} lacks items or replies; expected {COUNTS}")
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
    prompts = mt_bench_eval.judge_prompts(audit_dpo.config.RAW_INPUTS["mt_bench_prompts"].path.read_text("utf-8"))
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
            sent = mt_bench_eval.messages(prompts, item.category, turn, item.turns, item.responses, reference)
            jobs.append(Job(benchmark="mt_bench", prompt_id=item.prompt_id, turn=turn, messages=sent))
    return jobs


def jobs(generations: dict[str, list[Generation]]) -> list[Job]:
    """Return every judge call for one run's replies: AlpacaEval's, then MT-Bench's."""
    return alpaca_eval_jobs(generations["alpaca_eval"]) + mt_bench_jobs(generations["mt_bench"])


def pulled() -> dict[str, dict[str, list[Generation]]]:
    """Return the replies of every run pulled into runs/exp2, by model/arm/seed."""
    paths = {
        f"{model}/{arm}/seed{seed}": generations_path(model, arm, seed)
        for model in config.TRAINED_MODELS
        for arm in config.ARMS
        for seed in config.SEEDS
    }
    return {run: read_generations(path) for run, path in paths.items() if path.exists()}


def pulled_runs() -> dict[str, list[Job]]:
    """Return the judge calls of every run pulled into runs/exp2, by model/arm/seed."""
    return {run: jobs(generations) for run, generations in pulled().items()}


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
    return {"alpaca_eval": alpaca, "mt_bench": mt}
