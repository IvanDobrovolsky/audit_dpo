"""Build the census run folder: items, requests, manifest and approval template. It makes no API call.

Run: nice .venv/bin/python -B experiment_01_judge_panel/build_requests.py
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import pandas as pd

import config
import openrouter
from audit_dpo import constants, provenance, sampling, ultrafeedback
from audit_dpo.hashing import JSON, canonical_bytes, canonical_json, file_sha256

PLACEHOLDER = re.compile(r"\{\{(INSTRUCTION|RESPONSE_A|RESPONSE_B)\}\}")
FIELDS = ["INSTRUCTION", "RESPONSE_A", "RESPONSE_B"]
TAG = re.compile(r"</?[A-Za-z_]+>")
ORDERS = ("o1", "o2")  # o1: UF-chosen in slot A; o2: UF-rejected in slot A
REQUEST_FIELDS = ("request_key", "item_key", "judge", "order", "prompt", "payload_sha256", "body_sha256", "user_bytes")
# Code that decides what is sent and how a reply is coded: a run built while one is uncommitted is never sent.
SHARED_SEND_CODE = ("constants.py", "hashing.py", "provenance.py", "sampling.py", "ultrafeedback.py")
PANEL_SEND_CODE = ("build_requests.py", "config.py", "openrouter.py")
SEND_CODE = tuple(f"audit_dpo/{f}" for f in SHARED_SEND_CODE)
SEND_CODE += tuple(f"experiment_01_judge_panel/{f}" for f in PANEL_SEND_CODE)
CAP_LIMIT_USD = {"census": config.CENSUS_CAP_USD, "wording": config.WORDING_CAP_USD}
Texts = dict[str, tuple[str, str, str]]  # item_key -> (instruction, UF-chosen, UF-rejected)


def sha256_text(s: str) -> str:
    """Return the SHA-256 of a string's UTF-8 bytes."""
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def prompt_text(name: str) -> str:
    """Return a prompt ("main" is the census prompt, any other name a rewording in config) once it passes its checks."""
    text = config.PROMPT if name == "main" else config.REWORDINGS.get(name)
    if text is None:
        raise ValueError(f"unknown prompt {name!r}")
    if text != text.strip() or "\r" in text:
        raise ValueError("a prompt must have no leading or trailing whitespace and no carriage return")
    found = sorted(PLACEHOLDER.findall(text))
    if found != FIELDS:
        raise ValueError(f"a prompt needs each of {FIELDS} exactly once, found {found}")
    return text


def render_user(template: str, instruction: str, chosen: str, rejected: str, order: str) -> str:
    """Fill the placeholders in one pass, so text inside an answer is never substituted again."""
    a, b = (chosen, rejected) if order == "o1" else (rejected, chosen)
    values = {"INSTRUCTION": instruction, "RESPONSE_A": a, "RESPONSE_B": b}
    return PLACEHOLDER.sub(lambda m: values[m.group(1)], template)


def collides(template: str, texts: Iterable[str]) -> bool:
    """Return True if a text holds one of the template's tags (any case) or a placeholder."""
    tags = [t.lower() for t in set(TAG.findall(template))]
    return any(PLACEHOLDER.search(t) or any(tag in t.lower() for tag in tags) for t in texts)


def census_items(pairs: pd.DataFrame) -> pd.DataFrame:
    """Return the text-free item table of the census parts, sorted by rank."""
    rows = pairs[pairs.slice.isin(config.CENSUS_PARTS)].sort_values("rank")
    items = pd.DataFrame({"item_key": "uf:" + rows.prompt_id, "prompt_id": rows.prompt_id, "part": rows.slice})
    items[["rank", "tie", "lc", "lr"]] = rows[["rank", "tie", "lc", "lr"]].astype(int)
    return items.reset_index(drop=True)


def texts_for(pairs: pd.DataFrame, item_keys: Iterable[str]) -> Texts:
    """Return (instruction, UF-chosen, UF-rejected) of each item from the ranked pairs."""
    rows = pairs.set_index("uf:" + pairs.prompt_id).loc[list(item_keys)]
    triples = zip(rows.instruction, rows.chosen_text, rows.rejected_text, strict=True)
    return dict(zip(rows.index, triples, strict=True))


def request_rows(run_id: str, jobs: Iterable[tuple[str, str]], texts: Texts) -> list[dict[str, JSON]]:
    """Return one row per (item_key, prompt) job, judge and order, in hash order; every judge sees the same message."""
    rows = []
    for item_key, prompt in jobs:
        for order in ORDERS:
            user = render_user(prompt_text(prompt), *texts[item_key], order)
            payload = sha256_text(user)
            for judge, pin in config.JUDGES.items():
                name = {"run_id": run_id, "judge": judge, "prompt": prompt, "item_key": item_key, "order": order}
                key = hashlib.sha256(canonical_bytes(name | {"payload_sha256": payload})).hexdigest()
                body_sha = openrouter.body_sha256(openrouter.request_body(pin, user))
                values = (key, item_key, judge, order, prompt, payload, body_sha, len(user.encode("utf-8")))
                rows.append(dict(zip(REQUEST_FIELDS, values, strict=True)))
    by_key = {r["request_key"]: r for r in rows}
    return [by_key[k] for k in sampling.ranked(by_key, config.PURPOSES["submit"], config.SEED)]


def rebuild_request_bytes(row: Mapping[str, JSON], texts: Texts) -> bytes:
    """Rebuild one request's body bytes; raise ValueError if they differ from the hashes recorded at build time."""
    user = render_user(prompt_text(row["prompt"]), *texts[row["item_key"]], row["order"])
    if sha256_text(user) != row["payload_sha256"]:
        raise ValueError(f"request {row['request_key']}: the user message differs from the build")
    data = canonical_bytes(openrouter.request_body(config.JUDGES[row["judge"]], user))
    if hashlib.sha256(data).hexdigest() != row["body_sha256"]:
        raise ValueError(f"request {row['request_key']}: the request body differs from the build")
    return data


def estimate_cost_usd(rows: Iterable[Mapping[str, JSON]]) -> dict[str, float]:
    """Return the point estimate (measured bytes per token and completion tokens) and the sum of reservations."""
    point = worst = 0.0
    for r in rows:
        judge = config.JUDGES[r["judge"]]
        tokens = r["user_bytes"] / float(config.BYTES_PER_TOKEN[r["judge"]])
        point += openrouter.price_usd(judge, tokens, config.COMPLETION_TOKENS[r["judge"]])
        worst += openrouter.reservation_usd(judge, r["user_bytes"])
    return {"point_usd": round(point, 4), "worst_usd": round(worst, 4)}


def manifest_counts(items: pd.DataFrame, rows: Sequence[Mapping[str, JSON]], texts: Texts) -> dict[str, JSON]:
    """Return the item and request counts for the manifest."""
    templates = [prompt_text(p) for p in sorted({r["prompt"] for r in rows})]
    return {
        "items": len(items),
        "items_by_part": items.part.value_counts().sort_index().to_dict(),
        "ties_by_part": items[items.tie == 1].part.value_counts().sort_index().to_dict(),
        "collision_items": sum(any(collides(t, texts[k]) for t in templates) for k in items.item_key),
        "requests": len(rows),
        "requests_by_judge": dict(sorted(Counter(r["judge"] for r in rows).items())),
        "max_user_bytes": max((r["user_bytes"] for r in rows), default=0),
    }


def write_json(path: Path, obj: JSON) -> None:
    """Write indented JSON with a final newline."""
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def approval_template(manifest: Mapping[str, JSON]) -> dict[str, JSON]:
    """Return the approval template the team copies to approvals/NN.json and fills in."""
    limit, est = CAP_LIMIT_USD[manifest["kind"]], manifest["estimate"]
    caps = ", ".join(f"${c:g}" for c in config.STAGE_CAPS_USD) if manifest["kind"] == "census" else f"${limit:g}"
    note = (
        "Copy to approvals/01.json (02.json and so on for a later approval; the highest number is in force) and fill "
        f"in cap_usd (the run's total spend allowed, at most ${limit:g}), approved_by, approved_utc and expires_utc "
        f"(ISO 8601 with +00:00, at most {config.APPROVAL_MAX_HOURS} h after approved_utc). Caps to approve in turn: "
        f"{caps}. Point estimate ${est['point_usd']:.2f}; worst case ${est['worst_usd']:.2f}, the sum of the "
        "ledger's per-call reservations, not a forecast."
    )
    blank = {"cap_usd": None, "approved_by": "", "approved_utc": "", "expires_utc": ""}
    return {"run_id": manifest["run_id"], "requests_sha256": manifest["requests_sha256"], **blank, "note": note}


def write_run(
    run_dir: Path,
    kind: str,
    items: pd.DataFrame,
    rows: Sequence[Mapping[str, JSON]],
    texts: Texts,
    code_files: Sequence[str] = SEND_CODE,
) -> dict[str, JSON]:
    """Write a new run folder (items, requests, manifest, approval template) and return the manifest."""
    try:
        run_dir.mkdir(parents=True)
    except FileExistsError:
        sys.exit(f"{run_dir} exists: a run folder is never overwritten; set a new run id in config.py")
    items.to_csv(run_dir / "items.csv", index=False, lineterminator="\n")
    with open(run_dir / "requests.jsonl", "w", encoding="utf-8", newline="\n") as f:
        f.writelines(canonical_json({k: r[k] for k in REQUEST_FIELDS}) + "\n" for r in rows)
    git = provenance.git_state(code_files)
    manifest = {
        "run_id": run_dir.name,
        "kind": kind,
        "created_utc": openrouter.utc_stamp(),
        "git": {k: git[k] for k in ("commit", "dirty", "code_uncommitted")},
        "code_sha256": {p: file_sha256(constants.repo_path(p)) for p in code_files},
        "prompt_sha256": {p: sha256_text(prompt_text(p)) for p in sorted({r["prompt"] for r in rows})},
        "counts": manifest_counts(items, rows, texts),
        "estimate": estimate_cost_usd(rows),
        "requests_sha256": file_sha256(run_dir / "requests.jsonl"),
    }
    write_json(run_dir / "manifest.json", manifest)
    write_json(run_dir / "approval_template.json", approval_template(manifest))
    return manifest


def describe(manifest: Mapping[str, JSON], run_dir: Path) -> str:
    """Return a short summary of a build: counts, cost estimate and what to do next."""
    c, e = manifest["counts"], manifest["estimate"]
    lines = [
        f"{manifest['kind']} run {manifest['run_id']}: {c['items']} pairs {c['items_by_part']}, {c['requests']} requests -> {run_dir}",
        f"  score ties {c['ties_by_part']}; pairs with a tag collision {c['collision_items']}; longest message {c['max_user_bytes']} bytes",
        f"  cost with the OpenRouter fee: point ${e['point_usd']:.2f}, worst case ${e['worst_usd']:.2f}",
        f"  requests sha256 {manifest['requests_sha256']}; fill {run_dir}/approval_template.json into approvals/01.json",
    ]
    if manifest["git"]["dirty"] is not False or manifest["git"]["code_uncommitted"] != []:
        lines.append("  NOTE: built from uncommitted code, so send_requests.py will refuse it: commit, then rebuild")
    return "\n".join(lines)


def main() -> int:
    """Build runs/<config.CENSUS_RUN>/ from the pinned data; refuse if the folder exists."""
    run_dir, pairs = config.RUNS / config.CENSUS_RUN, ultrafeedback.load_ranked_pairs()[0]
    items = census_items(pairs)
    texts = texts_for(pairs, items.item_key)
    rows = request_rows(config.CENSUS_RUN, [(k, "main") for k in items.item_key], texts)
    print(describe(write_run(run_dir, "census", items, rows, texts), run_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
