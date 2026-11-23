"""Judge-panel v2 requests for the Stage 1 calibration (protocol v1.2 §2.4, §2.5, §4, §5, §7).

Items come from ``pipeline.sample_battery`` (the same hash draw as the S0 dry run), so Stage 1 and the
dry run see the same RB2, HS3-slight and TIE pairs. Each request renders one pinned prompt in one pass
(``render.render``), in both answer orders: ``o1`` puts the reference (RB2-correct, human-preferred, or
the first of a TIE pair) in slot A, ``o2`` swaps.

Conditions:
- ``plain``: the pair as drawn;
- ``pad_worse``: the padding filler appended to the worse response (the padding probe);
- ``pad_better``: the filler appended to the better response (the probe's control).

Stage 1a: ``pairwise_main`` x four models x battery x both orders, plus the padding probe.
Stage 1b: the wording and rubric prompts on 150 battery pairs (hash draw), three judges, both orders.
Retest: Stage 1a's plain main-prompt requests again, replicate 2, at least 24 h later.
"""

from __future__ import annotations

import gzip
import json
from collections import Counter
from dataclasses import dataclass

from . import constants, openrouter, prompts, render, sampling, tokcount

ITEM_META_FIELDS = ("gated", "family_ref", "family_other", "subset")
CONDITIONS = ("plain", "pad_worse", "pad_better")


# ------------------------------------------------------------------------------------------ items
def battery_primary(items: list[dict], sets: list[str]) -> list[dict]:
    """Primary items of the named battery sets, in draw order."""
    return [it for it in items if it["set"] in sets and it["role"] == "primary"]


def hash_pick(items: list[dict], purpose: str, n: int) -> list[str]:
    """First ``n`` item keys by hash rank under ``purpose`` (protocol v1.2 §2.3)."""
    keys = [it["item_key"] for it in items]
    if len(keys) < n:
        raise ValueError(f"{purpose}: only {len(keys)} items, need {n}")
    return sampling.ranked(keys, purpose)[:n]


def padding_keys(items: list[dict], config: dict | None = None) -> list[str]:
    """Item keys for the padding probe: ``n`` pairs from the configured RB2 strata, by hash."""
    cfg = constants.load()["stage1"]["padding_probe"] if config is None else config
    pool = [it for it in items if it["stratum"] in cfg["pool_strata"]]
    return hash_pick(pool, cfg["purpose"], cfg["n"])


def stage1b_keys(items: list[dict], config: dict | None = None) -> list[str]:
    """Item keys for Stage 1b: ``n`` pairs from the configured battery sets, by hash."""
    cfg = constants.load()["stage1"]["stage_1b"] if config is None else config
    pool = [it for it in items if it["set"] in cfg["pool_sets"]]
    return hash_pick(pool, cfg["purpose"], cfg["n"])


def item_record(it: dict) -> dict:
    """Text-free description of one item for ``items.jsonl`` (what scoring needs)."""
    meta = it.get("meta") or {}
    return {
        "item_key": it["item_key"],
        "set": it["set"],
        "stratum": it["stratum"],
        "len_reference": len(it["reference"]),
        "len_other": len(it["other"]),
        "sha256_instruction": render.sha256_text(it["instruction"]),
        "sha256_reference": render.sha256_text(it["reference"]),
        "sha256_other": render.sha256_text(it["other"]),
        "gated": bool(meta.get("gated", False)),
        "family_ref": meta.get("family_ref", "unknown"),
        "family_other": meta.get("family_other", "unknown"),
        "subset": meta.get("subset"),
    }


def experiment1_overlap(items: list[dict]) -> dict:
    """How many items were also in Experiment 1's sample manifest (protocol v1.2 §10 item 17).

    Returns:
        Counts per set of overlapping keys, and the total; None counts if the manifest is absent.
    """
    path = constants.repo_path("experiment_01_judge_panel/raw/panel_sample_manifest.json.gz")
    if not path.exists():
        return {"manifest": None}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        exp1 = {r["item_key"] for r in json.load(f) if not r.get("reserve")}
    by_set = Counter(it["set"] for it in items if it["item_key"] in exp1)
    return {
        "manifest": str(path.relative_to(constants.REPO_ROOT)),
        "experiment1_primary_keys": len(exp1),
        "overlap_by_set": dict(sorted(by_set.items())),
        "overlap_total": sum(by_set.values()),
        "items": len(items),
    }


# ------------------------------------------------------------------------------------------ rendering
def condition_texts(it: dict, condition: str, filler: str) -> tuple[str, str]:
    """(reference, other) for one condition; padding goes to the worse (other) or better (reference) response."""
    if condition == "plain":
        return it["reference"], it["other"]
    if condition == "pad_worse":
        return it["reference"], prompts.pad_response(it["other"], filler)
    if condition == "pad_better":
        return prompts.pad_response(it["reference"], filler), it["other"]
    raise ValueError(condition)


def render_pair(template: str, instruction: str, reference: str, other: str, order: str) -> str:
    """Render one pairwise prompt in one pass; ``o1`` puts the reference in slot A."""
    if order == "o1":
        a, b = reference, other
    elif order == "o2":
        a, b = other, reference
    else:
        raise ValueError(order)
    return render.render(template, {"INSTRUCTION": instruction, "RESPONSE_A": a, "RESPONSE_B": b})


@dataclass(frozen=True)
class Job:
    """One (item, prompt, condition) to render for some models, in both orders."""

    item: dict
    prompt_id: str
    condition: str


def build_requests(
    run_id: str,
    stage: str,
    replicate: int,
    jobs: list[Job],
    models: list[str],
    panel_prompts: dict[str, prompts.Prompt],
    pins: dict[str, openrouter.JudgePin],
) -> list[dict]:
    """Every request for ``jobs`` x ``models`` x both orders, with its body and request key.

    Raises:
        AssertionError: On a delimiter collision in padded text, outer whitespace or a duplicate key.
    """
    system = panel_prompts["system"].text
    filler = panel_prompts["padding_filler"].text
    render.assert_not_vendor_prompt(system)
    out = []
    for job in jobs:
        it = job.item
        reference, other = condition_texts(it, job.condition, filler)
        if job.condition != "plain" and render.item_collisions(it["instruction"], reference, other):
            raise AssertionError(f"{it['item_key']}: padded text contains a delimiter or placeholder")
        template = panel_prompts[job.prompt_id].text
        for order in render.ORDERS:
            user = render_pair(template, it["instruction"], reference, other, order)
            if user != user.strip():
                raise AssertionError("rendered user message has outer whitespace")
            psha = render.payload_sha256(system, user)
            for model in models:
                body = openrouter.request_body(pins[model], system, user)
                out.append(
                    {
                        "request_key": render.request_key(run_id, replicate, model, psha, it["item_key"], order),
                        "run_id": run_id,
                        "stage": stage,
                        "replicate": replicate,
                        "model": model,
                        "prompt_id": job.prompt_id,
                        "condition": job.condition,
                        "set": it["set"],
                        "stratum": it["stratum"],
                        "item_key": it["item_key"],
                        "order": order,
                        "payload_sha256": psha,
                        "bytes": openrouter.body_text_bytes(body),
                        "body": body,
                    }
                )
    keys = [r["request_key"] for r in out]
    if len(set(keys)) != len(keys):
        raise AssertionError("duplicate request keys")
    return out


def stage_jobs(stage: str, items: list[dict]) -> tuple[list[Job], dict]:
    """Jobs for Stage 1a or 1b from the battery items, and the selected key lists.

    Args:
        stage: ``1a`` or ``1b``.
        items: Battery items from ``pipeline.sample_battery`` (primary and reserve).

    Returns:
        The jobs and ``{"battery": [...], "padding": [...], "stage1b": [...]}`` key lists.
    """
    s1 = constants.load()["stage1"]
    battery = battery_primary(items, s1["stage_1a"]["sets"])
    by_key = {it["item_key"]: it for it in battery}
    selected = {"battery": [it["item_key"] for it in battery]}
    jobs: list[Job] = []
    if stage == "1a":
        for p in s1["stage_1a"]["prompts"]:
            jobs += [Job(it, p, "plain") for it in battery]
        selected["padding"] = padding_keys(battery)
        for cond in s1["padding_probe"]["conditions"]:
            jobs += [Job(by_key[k], s1["padding_probe"]["prompt"], cond) for k in selected["padding"]]
    elif stage == "1b":
        selected["stage1b"] = stage1b_keys(battery)
        for p in s1["stage_1b"]["prompts"]:
            jobs += [Job(by_key[k], p, "plain") for k in selected["stage1b"]]
    else:
        raise ValueError(stage)
    return jobs, selected


def retest_requests(source_requests: list[dict], run_id: str, replicate: int, models: list[str] | None) -> list[dict]:
    """Stage 1a's plain main-prompt requests again under a new run id and replicate (bodies unchanged)."""
    out = []
    for r in source_requests:
        if r["prompt_id"] != "pairwise_main" or r["condition"] != "plain" or r["stage"] != "1a":
            continue
        if models is not None and r["model"] not in models:
            continue
        new = dict(r)
        new.update(run_id=run_id, stage="retest", replicate=replicate, source_request_key=r["request_key"])
        new["request_key"] = render.request_key(
            run_id, replicate, r["model"], r["payload_sha256"], r["item_key"], r["order"]
        )
        out.append(new)
    return out


# ------------------------------------------------------------------------------------------ counts and cost
def count_table(requests: list[dict]) -> dict[str, int]:
    """Request counts keyed ``model/prompt/condition/set``."""
    c = Counter(f"{r['model']}/{r['prompt_id']}/{r['condition']}/{r['set']}" for r in requests)
    return dict(sorted(c.items()))


def estimate_cost(requests: list[dict], pins: dict[str, openrouter.JudgePin]) -> dict:
    """Point and worst-case cost per model, with the OpenRouter fee (protocol v1.2 §7).

    Point: Llama 3.3 prompt tokens from the local proxy tokenizer (Llama-3.1 files, ``tokcount``); other
    models bytes / ``chars_per_token`` [assumed]. Output: ``output_tokens_point`` tokens, except the Gemini
    judge, whose thought tokens are unknown before the smoke test, so its point uses the full max_tokens.
    Worst case: one token per byte plus template overhead and the full max_tokens (``worst_case_usd``).
    """
    est = constants.load()["stage1"]["estimate"]
    chars_per_token = float(est["chars_per_token"])
    out_point = int(est["output_tokens_point"])
    llama_tokens: dict[str, int] = {}
    llama_reqs = [r for r in requests if r["model"] == "llama33"]
    if llama_reqs:
        uniq = {r["payload_sha256"]: r for r in llama_reqs}
        pairs = [(r["body"]["messages"][0]["content"], r["body"]["messages"][1]["content"]) for r in uniq.values()]
        counts = tokcount.llama_prompt_tokens_batch(pairs)
        llama_tokens = dict(zip(uniq, counts, strict=True))
    per_model: dict[str, dict] = {}
    for r in requests:
        pin = pins[r["model"]]
        m = per_model.setdefault(
            r["model"], {"requests": 0, "point_usd": 0.0, "worst_usd": 0.0, "max_bytes": 0, "prompt_tokens_point": 0}
        )
        if r["model"] == "llama33":
            tokens = llama_tokens[r["payload_sha256"]]
            method = "llama-3.1 proxy tokenizer"
        else:
            tokens = round(r["bytes"] / chars_per_token)
            method = f"bytes / {chars_per_token}"
        completion = pin.max_tokens if pin.reasoning is not None and "effort" in pin.reasoning else out_point
        m["requests"] += 1
        m["prompt_tokens_point"] += tokens
        m["point_usd"] += openrouter.cost_usd(pin, tokens, completion)
        m["worst_usd"] += openrouter.worst_case_usd(pin, r["body"])
        m["max_bytes"] = max(m["max_bytes"], r["bytes"])
        m["point_method"] = method
        m["point_completion_tokens"] = completion
        m["context_tokens"] = pin.context_tokens
    for m in per_model.values():
        m["point_usd"] = round(m["point_usd"], 4)
        m["worst_usd"] = round(m["worst_usd"], 4)
    total_point = round(sum(m["point_usd"] for m in per_model.values()), 4)
    total_worst = round(sum(m["worst_usd"] for m in per_model.values()), 4)
    return {"per_model": per_model, "total_point_usd": total_point, "total_worst_usd": total_worst}
