"""Stand-in replies to every pinned benchmark prompt, and fake judges' reply heads, for the eval tests."""

import pandas as pd
from pydantic import JsonValue

import audit_dpo.config
import audit_dpo.eval.config
from audit_dpo import openai_api
from audit_dpo.eval.jobs import Generation, arena_hard_questions, pinned_lines

SENT = [name for name in audit_dpo.eval.config.JUDGES if name not in audit_dpo.eval.config.RETIRED]  # judges called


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


def cap(body: dict[str, JsonValue]) -> JsonValue:
    """Return a call's token cap, sent as max_tokens to OpenRouter and as max_completion_tokens to OpenAI."""
    return body.get("max_tokens", body.get("max_completion_tokens"))


def served(body: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """Return what a fake reply to a call must name to pass its API's checks: the model and its provider or tier."""
    name = next(name for name, pin in audit_dpo.eval.config.JUDGES.items() if pin["model"] == body["model"])
    pin = audit_dpo.eval.config.JUDGES[name]
    if audit_dpo.eval.config.API[name] is openai_api:
        return {"model": pin["served_models"][0], "service_tier": pin["service_tier"]}
    return {"model": pin["served_models"][0], "provider": pin["served_provider"]}
