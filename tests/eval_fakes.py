"""Stand-in replies to every pinned benchmark prompt, for the eval tests."""

import pandas as pd

import audit_dpo.config
from audit_dpo.eval.jobs import Generation, arena_hard_questions, pinned_lines


def stand_in(reply: str) -> dict[str, list[Generation]]:
    """Return the pinned prompts with every reply set to one text, for tests."""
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
