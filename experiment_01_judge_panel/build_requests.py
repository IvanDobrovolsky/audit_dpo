"""Build the census run folder: items, requests, manifest and approval template. It makes no API call.

Run: nice .venv/bin/python -B experiment_01_judge_panel/build_requests.py
"""

from __future__ import annotations

import datetime as dt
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
from audit_dpo import constants, pipeline, sampling, uf_source
from audit_dpo.hashspec import JSON, canonical_bytes, canonical_json, file_sha256

PLACEHOLDER = re.compile(r"\{\{(INSTRUCTION|RESPONSE_A|RESPONSE_B)\}\}")
FIELDS = ("INSTRUCTION", "RESPONSE_A", "RESPONSE_B")
TAG = re.compile(r"</?[A-Za-z_]+>")
ORDERS = ("o1", "o2")  # o1: UF-chosen in slot A; o2: UF-rejected in slot A
ITEM_COLUMNS = ["item_key", "prompt_id", "part", "rank", "tie", "lc", "lr"]
ITEM_COLUMNS += ["source", "task", "fg_chosen", "fg_rejected"]
REQUEST_FIELDS = ("request_key", "item_key", "judge", "order", "prompt", "payload_sha256", "body_sha256", "user_bytes")
# Code that decides what is sent and how a reply is coded: a run built while one is uncommitted is never sent.
SHARED_SEND_CODE = ("constants.py", "constants.yaml", "frame.py", "hashspec.py", "pipeline.py", "sampling.py")
PANEL_SEND_CODE = ("build_requests.py", "config.py", "openrouter.py")
SEND_CODE = tuple(f"audit_dpo/{f}" for f in SHARED_SEND_CODE)
SEND_CODE += tuple(f"experiment_01_judge_panel/{f}" for f in PANEL_SEND_CODE)
CAP_LIMIT_USD = {"census": config.CENSUS_CAP_USD, "wording": config.WORDING_CAP_USD}
Texts = dict[str, tuple[str, str, str]]  # item_key -> (instruction, UF-chosen, UF-rejected)
Fine = dict[str, tuple[float | None, float | None]]  # prompt_id -> fine-grained score of UF-chosen, UF-rejected


def sha256_text(s: str) -> str:
    """Return the SHA-256 of a string's UTF-8 bytes."""
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def check_template(text: str) -> None:
    """Raise ValueError unless a prompt has no outer whitespace or carriage return and each placeholder once."""
    if text != text.strip() or "\r" in text:
        raise ValueError("a prompt must have no leading or trailing whitespace and no carriage return")
    found = sorted(PLACEHOLDER.findall(text))
    if found != sorted(FIELDS):
        raise ValueError(f"a prompt needs each of {list(FIELDS)} exactly once, found {found}")


def prompt_text(name: str) -> str:
    """Return a checked prompt: "main" is the pinned census prompt, any other name a rewording in config."""
    if name == "main" and sha256_text(config.PROMPT) != config.PROMPT_SHA256:
        raise ValueError("config.PROMPT differs from config.PROMPT_SHA256")
    if name != "main" and name not in config.REWORDINGS:
        raise ValueError(f"unknown prompt {name!r}")
    text = config.PROMPT if name == "main" else config.REWORDINGS[name]
    check_template(text)
    return text


def render_user(template: str, instruction: str, chosen: str, rejected: str, order: str) -> str:
    """Fill the placeholders in one pass, so text inside an answer is never substituted again."""
    if order not in ORDERS:
        raise ValueError(f"unknown order {order!r}")
    a, b = (chosen, rejected) if order == "o1" else (rejected, chosen)
    values = {"INSTRUCTION": instruction, "RESPONSE_A": a, "RESPONSE_B": b}
    return PLACEHOLDER.sub(lambda m: values[m.group(1)], template)


def collides(template: str, texts: Iterable[str]) -> bool:
    """Return True if a text holds one of the template's tags (any case) or a placeholder."""
    tags = [t.lower() for t in set(TAG.findall(template))]
    return any(PLACEHOLDER.search(t) or any(tag in t.lower() for tag in tags) for t in texts)


def census_rows(fr: pd.DataFrame, parts: Sequence[str]) -> pd.DataFrame:
    """Return the frame rows of the given slices, sorted by rank."""
    return fr[fr.slice.isin(parts)].sort_values("rank")


def fine_scores_of_answer(record: dict[str, JSON], text: str, overall: float) -> set[float]:
    """Return the fine-grained scores of a raw record's completions with this text and overall score."""
    return {
        float(c["fine-grained_score"])
        for c in record["completions"]
        if c["response"] == text and c.get("overall_score") is not None and float(c["overall_score"]) == overall
    }


def fine_grained_scores(rows: pd.DataFrame, paths: Mapping[str, Path]) -> Fine:
    """Return each pair's UF fine-grained score of both answers, matched by text and overall score; None if not unique.

    Raises:
        ValueError: If an answer of some pair is in no raw file.
    """
    want: dict[str, list[tuple]] = {}
    for r in rows.itertuples(index=False):
        want.setdefault(r.instruction, []).append(r)
    found: Fine = {}
    for path in sorted(paths.values(), key=lambda p: p.name):
        with open(path, encoding="utf-8") as fh:
            for record in map(json.loads, fh):
                for r in want.get(record["instruction"], ()):
                    if r.prompt_id in found:
                        continue
                    pair = (
                        fine_scores_of_answer(record, r.chosen_text, r.score_chosen),
                        fine_scores_of_answer(record, r.rejected_text, r.score_rejected),
                    )
                    if all(pair):
                        found[r.prompt_id] = tuple(next(iter(s)) if len(s) == 1 else None for s in pair)
    missing = len(set(rows.prompt_id) - set(found))
    if missing:
        raise ValueError(f"{missing} pairs have an answer that is in no raw UltraFeedback file")
    return found


def item_table(rows: pd.DataFrame, source: Mapping[str, str], fine: Fine) -> pd.DataFrame:
    """Return the text-free item table (``ITEM_COLUMNS``) of the given frame rows."""
    out = pd.DataFrame({"item_key": "uf:" + rows.prompt_id, "prompt_id": rows.prompt_id, "part": rows.slice})
    out[["rank", "tie", "lc", "lr"]] = rows[["rank", "tie", "lc", "lr"]].astype(int)
    out["source"] = rows.prompt_id.map(source)
    out["task"] = out.source.isin(uf_source.TASK_SOURCES).astype(int)
    out["fg_chosen"] = [fine[p][0] for p in rows.prompt_id]
    out["fg_rejected"] = [fine[p][1] for p in rows.prompt_id]
    return out.reset_index(drop=True)[ITEM_COLUMNS]


def census_items(fr: pd.DataFrame) -> pd.DataFrame:
    """Return the census item table, with source, task and fine-grained scores read from the pinned raw files."""
    for name in constants.load()["inputs"]:
        if name.startswith(uf_source.PIN_PREFIX):
            pipeline.verify_input(name)
    rows = census_rows(fr, config.CENSUS_PARTS)
    paths = uf_source.raw_paths()
    source = dict(zip(rows.prompt_id, uf_source.sources(rows.instruction, paths), strict=True))
    return item_table(rows, source, fine_grained_scores(rows, paths))


def texts_for(fr: pd.DataFrame, item_keys: Iterable[str]) -> Texts:
    """Return (instruction, UF-chosen, UF-rejected) of each item from the frame."""
    rows = fr.set_index("uf:" + fr.prompt_id).loc[list(item_keys)]
    triples = zip(rows.instruction, rows.chosen_text, rows.rejected_text, strict=True)
    return dict(zip(rows.index, triples, strict=True))


def request_key(run_id: str, judge: str, prompt: str, item_key: str, order: str, payload_sha256: str) -> str:
    """Return the SHA-256 of the canonical record that names one request."""
    rec = {"run_id": run_id, "judge": judge, "prompt": prompt, "item_key": item_key, "order": order}
    return hashlib.sha256(canonical_bytes(rec | {"payload_sha256": payload_sha256})).hexdigest()


def request_rows(run_id: str, jobs: Iterable[tuple[str, str]], texts: Texts) -> list[dict[str, JSON]]:
    """Return one row per (item_key, prompt) job, judge and order, in hash order; every judge sees the same message."""
    rows = []
    for item_key, prompt in jobs:
        for order in ORDERS:
            user = render_user(prompt_text(prompt), *texts[item_key], order)
            payload = sha256_text(user)
            for judge, pin in config.JUDGES.items():
                key = request_key(run_id, judge, prompt, item_key, order, payload)
                body_sha = openrouter.body_sha256(openrouter.request_body(pin, user))
                values = (key, item_key, judge, order, prompt, payload, body_sha, len(user.encode("utf-8")))
                rows.append(dict(zip(REQUEST_FIELDS, values, strict=True)))
    by_key = {r["request_key"]: r for r in rows}
    return [by_key[k] for k in sampling.ranked(by_key, config.PURPOSES["submit"], config.SEED)]


def rebuild_request_bytes(row: Mapping[str, JSON], texts: Texts) -> bytes:
    """Rebuild one request's body bytes and check them against the hashes recorded at build time.

    Raises:
        ValueError: If the user message or the body differs from the build.
    """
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
        "items_by_part": {str(k): int(v) for k, v in items.part.value_counts().sort_index().items()},
        "ties_by_part": {str(k): int(v) for k, v in items[items.tie == 1].part.value_counts().sort_index().items()},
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
    git = pipeline.git_state(code_files)
    manifest = {
        "run_id": run_dir.name,
        "kind": kind,
        "created_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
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
    run_dir = config.RUNS / config.CENSUS_RUN
    if run_dir.exists():
        sys.exit(f"{run_dir} exists: a run folder is never overwritten; set a new run id in config.py")
    fr, _ = pipeline.load_frame()
    items = census_items(fr.frame)
    texts = texts_for(fr.frame, items.item_key)
    rows = request_rows(config.CENSUS_RUN, [(k, "main") for k in items.item_key], texts)
    print(describe(write_run(run_dir, "census", items, rows, texts), run_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
