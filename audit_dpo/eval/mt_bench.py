"""MT-Bench's single-answer grading as FastChat's code at the pinned commit runs it: prompts, ratings and scores."""
# Ported with changes from github.com/lm-sys/FastChat at 587d5cf (Apache-2.0, LICENSES/FastChat.txt).

import json
import re

import pandas as pd
from pydantic import BaseModel, ConfigDict

NEED_REFERENCE = ("math", "reasoning", "coding")  # FastChat's NEED_REF_CATS that MT-Bench has (common.py)


class JudgePrompt(BaseModel):
    """One of FastChat's judge prompts: its name, system message and user template (judge_prompts.jsonl)."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    name: str
    system_prompt: str
    prompt_template: str


def judge_prompts(text: str) -> dict[str, JudgePrompt]:
    """Return FastChat's judge prompts by name from the lines of judge_prompts.jsonl."""
    prompts = (JudgePrompt.model_validate(json.loads(line)) for line in text.splitlines() if line.strip())
    return {p.name: p for p in prompts}


def template_name(category: str, turn: int) -> str:
    """Return the judge prompt FastChat grades a turn with: math for the reference categories, multi-turn for turn 2."""
    name = "single-math-v1" if category in NEED_REFERENCE else "single-v1"  # gen_judgment.py, make_judge_single
    return f"{name}-multi-turn" if turn == 2 else name


def messages(
    prompts: dict[str, JudgePrompt],
    category: str,
    turn: int,
    questions: list[str],
    answers: list[str],
    reference: list[str] | None,
) -> list[dict[str, str]]:
    """Return the judge's messages for one turn: its prompt, and GPT-4's reference for the reference categories only."""
    prompt = prompts[template_name(category, turn)]
    if category not in NEED_REFERENCE:
        reference = None
    if turn == 1:
        slots = {"question": questions[0], "answer": answers[0]}
    else:
        slots = {"question_1": questions[0], "question_2": questions[1], "answer_1": answers[0], "answer_2": answers[1]}
    if reference is not None:
        slots |= {"ref_answer_1": reference[0]} | ({"ref_answer_2": reference[1]} if turn == 2 else {})
    return [
        {"role": "system", "content": prompt.system_prompt},
        {"role": "user", "content": prompt.prompt_template.format(**slots)},
    ]


def rating(judgment: str | None) -> float:
    """Return the judgment's [[rating]], or else its first [rating], as run_judge_single reads them; -1 for none."""
    if not isinstance(judgment, str):
        return -1.0
    found = re.search(r"\[\[(\d+\.?\d*)\]\]", judgment) or re.search(r"\[(\d+\.?\d*)\]", judgment)
    return float(found.group(1)) if found else -1.0


def scores(rated: pd.DataFrame) -> dict[str, float | int]:
    """Return the turn-1, turn-2 and overall means without a -1 (show_result.display_result_single), and their count."""
    kept = rated[rated.rating != -1]
    return {
        "turn_1": kept[kept.turn == 1].rating.mean(),
        "turn_2": kept[kept.turn == 2].rating.mean(),
        "average": kept.rating.mean(),
        "n_rated": len(kept),
    }
