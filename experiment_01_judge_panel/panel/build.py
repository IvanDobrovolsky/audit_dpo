"""Judge-panel census items, request rows and cost estimate."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TypedDict

import numpy as np
import pandas as pd

from audit_dpo import sampling, uf_source
from audit_dpo.hashspec import JSON, canonical_bytes

from . import load_config, openrouter, prompts

DROPPED = "H50"
ANNOTATION_COLUMNS = ["source", "regime", "aspects_chosen", "aspects_rejected"]
ITEM_COLUMNS = [
    "item_key",
    "prompt_id",
    "uf_row",
    "rank",
    "part",
    "tie",
    "score_chosen",
    "score_rejected",
    "lc",
    "lr",
    "sha256_instruction",
    "sha256_chosen",
    "sha256_rejected",
    "collision",
    *ANNOTATION_COLUMNS,
]
Texts = dict[str, tuple[str, str, str]]  # item_key -> (instruction, UF-chosen, UF-rejected)


class RequestRow(TypedDict):
    """One text-free request row, as written to ``requests.jsonl``."""

    request_key: str
    run_id: str
    set: str
    replicate: int
    judge: str
    prompt_id: str
    item_key: str
    order: str
    payload_sha256: str
    body_sha256: str
    bytes: int  # UTF-8 bytes of the user message
    worst_usd: float


def config() -> dict[str, JSON]:
    """Return the ``judge_panel`` block of ``config.yaml``."""
    return load_config()["judge_panel"]


def judges() -> list[str]:
    """Return the panel's judge ids in table order."""
    return list(config()["judges"])


def comparison_slice() -> str:
    """Return the name of the comparison slice.

    Raises:
        ValueError: If the configured slice is not E20.
    """
    name = config()["comparison_slice"]
    if name != "E20":  # the only frame slice disjoint from H50
        raise ValueError(f"comparison_slice must be E20, got {name!r}")
    return name


def sha256_text(s: str) -> str:
    """Return the SHA-256 hex digest of a UTF-8 string."""
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def census_frame(fr: pd.DataFrame) -> pd.DataFrame:
    """Return the census rows of the frame (H50 and the comparison slice), sorted by rank."""
    return fr[fr.in_h50 | (fr.slice == comparison_slice())].sort_values("rank")


def uf_annotations(fr: pd.DataFrame, paths: dict[str, Path] | None = None) -> pd.DataFrame:
    """Return each pair's UltraFeedback source, regime and fine-grained score of both responses.

    Args:
        fr: Frame rows with ``prompt_id``, ``instruction``, the texts and the scores.
        paths: ``{source: path}`` of the raw files; defaults to ``uf_source.raw_paths()``.

    Returns:
        One row per prompt_id (the index) with ``ANNOTATION_COLUMNS``. A response is matched by text and overall
        score; its fine-grained score is empty if the matches disagree.

    Raises:
        ValueError: If an instruction or a response is not in the raw files.
    """
    paths = uf_source.raw_paths() if paths is None else paths
    src = uf_source.sources(fr.instruction, paths)
    want: dict[str, list[tuple[str, str, str, float, float]]] = {}
    for r in fr.itertuples(index=False):
        want.setdefault(r.instruction, []).append(
            (r.prompt_id, r.chosen_text, r.rejected_text, float(r.score_chosen), float(r.score_rejected))
        )
    scores: dict[str, tuple[float | None, float | None]] = {}
    for _, path in sorted(paths.items(), key=lambda item: item[1].name):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                for pid, chosen, rejected, s_c, s_r in want.get(rec["instruction"], ()):
                    if pid in scores:
                        continue
                    found = []
                    for text, overall in ((chosen, s_c), (rejected, s_r)):
                        fg = {
                            float(c["fine-grained_score"])
                            for c in rec["completions"]
                            if c["response"] == text
                            and c.get("overall_score") is not None
                            and float(c["overall_score"]) == overall
                        }
                        found.append(fg)
                    if all(found):
                        scores[pid] = tuple(next(iter(fg)) if len(fg) == 1 else None for fg in found)
    missing = [p for p in fr.prompt_id if p not in scores]
    if missing:
        raise ValueError(f"{len(missing)} pairs have a response not found in the raw UltraFeedback files")
    return pd.DataFrame(
        {
            "source": src.to_numpy(),
            "regime": uf_source.regime(src).to_numpy(),
            "aspects_chosen": [scores[p][0] for p in fr.prompt_id],
            "aspects_rejected": [scores[p][1] for p in fr.prompt_id],
        },
        index=pd.Index(fr.prompt_id.to_numpy(), name="prompt_id"),
    )


def census_items(fr: pd.DataFrame, template: str, annotations: pd.DataFrame) -> tuple[pd.DataFrame, Texts]:
    """Return the census item table (``ITEM_COLUMNS``, sorted by rank) and the pair texts by item key.

    Args:
        fr: The frame from ``frame.build_frame``, texts included.
        template: The pairwise prompt, for the collision check.
        annotations: ``uf_annotations`` of the census pairs, indexed by prompt_id.

    Raises:
        ValueError: If a census pair has no annotations.
    """
    cmp_slice = comparison_slice()
    sel = census_frame(fr)
    ann = annotations.reindex(sel.prompt_id)
    if ann.source.isna().any():
        raise ValueError("annotations are missing for some census pairs")
    items = pd.DataFrame(
        {
            "item_key": "uf:" + sel.prompt_id,
            "prompt_id": sel.prompt_id,
            "uf_row": sel.uf_row.astype(int),
            "rank": sel["rank"].astype(int),
            "part": np.where(sel.in_h50, DROPPED, cmp_slice),
            "tie": sel.tie.astype(bool),
            "score_chosen": sel.score_chosen.astype(float),
            "score_rejected": sel.score_rejected.astype(float),
            "lc": sel.lc.astype(int),
            "lr": sel.lr.astype(int),
            "sha256_instruction": [sha256_text(t) for t in sel.instruction],
            "sha256_chosen": [sha256_text(t) for t in sel.chosen_text],
            "sha256_rejected": [sha256_text(t) for t in sel.rejected_text],
            "collision": [
                bool(prompts.collisions(template, a, b, c))
                for a, b, c in zip(sel.instruction, sel.chosen_text, sel.rejected_text, strict=True)
            ],
            **{col: ann[col].to_numpy() for col in ANNOTATION_COLUMNS},
        }
    ).reset_index(drop=True)
    texts = {
        k: (a, b, c)
        for k, a, b, c in zip(items.item_key, sel.instruction, sel.chosen_text, sel.rejected_text, strict=True)
    }
    return items[ITEM_COLUMNS], texts


def texts_for(fr: pd.DataFrame, item_keys: Iterable[str]) -> Texts:
    """Return the texts of the given items from the frame.

    Raises:
        KeyError: If an item is not in the frame.
    """
    by_key = fr.set_index("uf:" + fr.prompt_id)
    rows = by_key.loc[list(item_keys)]
    return {
        k: (a, b, c)
        for k, a, b, c in zip(rows.index, rows.instruction, rows.chosen_text, rows.rejected_text, strict=True)
    }


def check_texts(items: pd.DataFrame, texts: Texts) -> None:
    """Check every item's texts against the hashes in the item table.

    Raises:
        ValueError: On a missing text or a hash mismatch.
    """
    for r in items.itertuples(index=False):
        if r.item_key not in texts:
            raise ValueError(f"{r.item_key}: no text")
        got = tuple(sha256_text(t) for t in texts[r.item_key])
        if got != (r.sha256_instruction, r.sha256_chosen, r.sha256_rejected):
            raise ValueError(f"{r.item_key}: text differs from the item table")


def payload_sha256(user: str) -> str:
    """Return the SHA-256 of what the model reads: canonical ``{"messages": [user]}``."""
    messages = [{"role": "user", "content": user}]
    return hashlib.sha256(canonical_bytes({"messages": messages})).hexdigest()


def request_key(run_id: str, replicate: int, judge: str, payload_sha: str, item_key: str, order: str) -> str:
    """Return the SHA-256 of canonical ``{run_id, replicate, judge, payload_sha256, item_key, order}``."""
    rec = {
        "run_id": run_id,
        "replicate": replicate,
        "judge": judge,
        "payload_sha256": payload_sha,
        "item_key": item_key,
        "order": order,
    }
    return hashlib.sha256(canonical_bytes(rec)).hexdigest()


def render_user(
    panel_prompts: dict[str, prompts.Prompt], prompt_id: str, texts: Texts, item_key: str, order: str
) -> str:
    """Render the user message for one item, prompt and answer order.

    Raises:
        ValueError: If the message has outer whitespace.
    """
    instruction, chosen, rejected = texts[item_key]
    user = prompts.render_pair(panel_prompts[prompt_id].text, instruction, chosen, rejected, order)
    if user != user.strip():
        raise ValueError("rendered user message has outer whitespace")
    return user


def body_sha256(body: dict[str, JSON]) -> str:
    """Return the SHA-256 of a request body as canonical JSON."""
    return hashlib.sha256(canonical_bytes(body)).hexdigest()


def submit_order(request_keys: Iterable[str], seed: str | None = None) -> list[str]:
    """Return request keys in the order a run sends them: ascending hash under the ``submit`` purpose."""
    # Hash order mixes judges, answer orders and pairs, so drift during a long run is spread evenly.
    return sampling.ranked(request_keys, config()["purposes"]["submit"], seed)


def build_requests(
    run_id: str,
    set_name: str,
    jobs: Sequence[tuple[str, str, int]],
    texts: Texts,
    panel_prompts: dict[str, prompts.Prompt],
    pins: dict[str, openrouter.JudgePin],
    judge_ids: Sequence[str],
) -> list[RequestRow]:
    """Build request rows for each ``(item_key, prompt_id, replicate)`` job, judge and order, in submission order.

    Raises:
        ValueError: On duplicate request keys.
    """
    rows: list[RequestRow] = []
    for item_key, prompt_id, replicate in jobs:
        for order in prompts.ORDERS:
            user = render_user(panel_prompts, prompt_id, texts, item_key, order)
            psha = payload_sha256(user)
            n_bytes = len(user.encode("utf-8"))
            for judge in judge_ids:
                pin = pins[judge]
                body = openrouter.request_body(pin, user)
                rows.append(
                    {
                        "request_key": request_key(run_id, replicate, judge, psha, item_key, order),
                        "run_id": run_id,
                        "set": set_name,
                        "replicate": replicate,
                        "judge": judge,
                        "prompt_id": prompt_id,
                        "item_key": item_key,
                        "order": order,
                        "payload_sha256": psha,
                        "body_sha256": body_sha256(body),
                        "bytes": n_bytes,
                        "worst_usd": openrouter.worst_case_usd_bytes(pin, n_bytes),
                    }
                )
    keys = [r["request_key"] for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate request keys")
    rank = {k: i for i, k in enumerate(submit_order(keys))}
    rows.sort(key=lambda r: rank[r["request_key"]])
    return rows


def request_body(
    row: RequestRow, texts: Texts, panel_prompts: dict[str, prompts.Prompt], pins: dict[str, openrouter.JudgePin]
) -> dict[str, JSON]:
    """Rebuild one request's body and check it against the hashes recorded at build time.

    Raises:
        ValueError: If the payload or body differs from the build.
    """
    user = render_user(panel_prompts, row["prompt_id"], texts, row["item_key"], row["order"])
    if payload_sha256(user) != row["payload_sha256"]:
        raise ValueError(f"{row['request_key']}: payload differs from the build")
    body = openrouter.request_body(pins[row["judge"]], user)
    if body_sha256(body) != row["body_sha256"]:
        raise ValueError(f"{row['request_key']}: body differs from the build")
    return body


def count_table(rows: Iterable[RequestRow], part_of: dict[str, str]) -> dict[str, int]:
    """Return request counts keyed ``judge/prompt/order/part``."""
    c = Counter(f"{r['judge']}/{r['prompt_id']}/{r['order']}/{part_of[r['item_key']]}" for r in rows)
    return dict(sorted(c.items()))


def estimate_cost(rows: Iterable[RequestRow], pins: dict[str, openrouter.JudgePin]) -> dict[str, JSON]:
    """Return the point and worst-case cost per judge and in total, OpenRouter fee included."""
    est = config()["estimate"]
    per: dict[str, dict[str, int | float | None]] = {}
    for r in rows:
        j = r["judge"]
        pin = pins[j]
        m = per.setdefault(j, {"requests": 0, "bytes": 0, "max_bytes": 0, "point_usd": 0.0, "worst_usd": 0.0})
        tokens = r["bytes"] / float(est["bytes_per_token"][j])
        m["requests"] += 1
        m["bytes"] += r["bytes"]
        m["max_bytes"] = max(m["max_bytes"], r["bytes"])
        m["point_usd"] += openrouter.cost_usd(pin, tokens, int(est["completion_tokens"][j]))
        m["worst_usd"] += r["worst_usd"]
    for j, m in per.items():
        m["point_usd"] = round(m["point_usd"], 4)
        m["worst_usd"] = round(m["worst_usd"], 4)
        m["max_context_share"] = round(m["max_bytes"] / pins[j].context_tokens, 4) if pins[j].context_tokens else None
    return {
        "per_judge": dict(sorted(per.items())),
        "total_point_usd": round(sum(m["point_usd"] for m in per.values()), 4),
        "total_worst_usd": round(sum(m["worst_usd"] for m in per.values()), 4),
        "method": "point: bytes / bytes_per_token and completion_tokens per call (judge_panel.estimate); "
        "worst: one token per byte + chat_overhead_tokens + max_tokens; both include the OpenRouter fee",
    }
