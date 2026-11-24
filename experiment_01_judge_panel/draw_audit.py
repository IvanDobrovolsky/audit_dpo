"""Draw the author audit from the finished census and write the blinded sheets, the key and the instructions."""

from __future__ import annotations

import csv
import io
import secrets
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import active_ppi
import build_requests
import census_verdicts
import config
import openrouter
from audit_dpo import provenance, sampling, ultrafeedback
from audit_dpo.hashing import JSON, file_sha256

SHEET_COLUMNS = ["id", "instruction", "response_A", "response_B", "question", "label"]
PLACES = {"{{INSTRUCTION}}": "[instruction]", "{{RESPONSE_A}}": "[response A]", "{{RESPONSE_B}}": "[response B]"}
DRAW_CODE = ("active_ppi.py", "census_verdicts.py", "draw_audit.py")
CODE_FILES = (*build_requests.SEND_CODE, *(f"experiment_01_judge_panel/{f}" for f in DRAW_CODE))
QUESTION = config.PROMPT.rsplit("</response_B>", 1)[1].strip()


def instructions_text() -> str:
    """Return the labelling instructions, quoting the judges' prompt with the pair's places in brackets."""
    shown = config.PROMPT
    for placeholder, place in PLACES.items():
        shown = shown.replace(placeholder, place)
    sheets = ", ".join(f"sheets/{a}.csv" for a in config.AUTHORS)
    return (
        "Author audit: labelling instructions\n\n"
        "Label before you see any judge-panel result. Do not open the key/ folder.\n"
        "Work alone: do not discuss pairs with the other authors until all three sheets are back.\n"
        "Do not use AI tools while labelling.\n\n"
        "Each row of your sheet is one user instruction and two responses, A and B. Each judge was sent only this\n"
        "text, with the row's instruction and responses in place of the bracketed words:\n\n"
        f"---\n{shown}\n---\n\n"
        f"Answer the same question, which is also in the question column of your sheet:\n{QUESTION}\n\n"
        "Write A or B in the label column of every row. You must choose one; there is no tie and no skip.\n"
        "Change nothing else. Open the file so that cells stay plain text (for example Google Sheets: File >\n"
        "Import, with 'Convert text to numbers, dates, and formulas' unticked): a few texts start with = or -.\n"
        "When you are done, save it as CSV under labels/ in this folder, with the same file name.\n"
        f"Sheets: {sheets}\n"
    )


def check_census_complete(census_dir: Path) -> None:
    """Raise ValueError unless the folder is a built census with no open request."""
    census_verdicts.check_census_build(census_dir)
    if census_verdicts.open_request_count(census_dir):
        raise ValueError(f"the census {census_dir.name} is not complete: resume it, then draw the audit")


def draw_flip_check(h50: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return Part F as a mask over H50, drawn uniformly by hash rank from the Reversed pairs, and each pair's pi_F."""
    is_reversed = (h50.cls == census_verdicts.REVERSED).to_numpy()
    pool = h50.item_key[is_reversed].tolist()
    n = min(config.N_FLIP_CHECK, len(pool))
    drawn = sampling.draw(pool, config.PURPOSES["flip_check"], n)
    return h50.item_key.isin(drawn).to_numpy(), np.where(is_reversed, n / len(pool) if pool else 0.0, 0.0)


def draw_active(h50: pd.DataFrame, in_f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return Part A as a mask over H50, a sequential Poisson draw outside Part F that fills the audit, and each pi_A."""
    n_a = config.N_FLIP_CHECK + config.N_ACTIVE - int(in_f.sum())
    lam = active_ppi.poisson_sizes(h50.f.to_numpy(dtype=np.float64), config.ACTIVE_FLOOR)
    u = active_ppi.hash_uniforms(h50.item_key.tolist(), config.PURPOSES["active"])
    # Every Reversed pair has f = 1 and so the same size: the sum outside Part F is the same whichever pairs it took.
    return active_ppi.poisson_draw(u, lam, n_a, ~in_f)


def author_order(salt: str, author: str, item_key: str) -> str:
    """Return the author's answer order for a pair: o1 puts UF-chosen in slot A, o2 in slot B."""
    return ("o1", "o2")[sampling.hash_int(config.PURPOSES["sheet_order"], f"{salt}|{author}|{item_key}") % 2]


def draw_key(pairs: pd.DataFrame, salt: str) -> pd.DataFrame:
    """Draw Parts F and A from H50 and return the key, one row per drawn pair, sorted by opaque sheet id."""
    h50 = pairs[pairs.part == "H50"].reset_index(drop=True)
    if len(h50) < config.N_FLIP_CHECK + config.N_ACTIVE:
        raise ValueError("H50 has fewer pairs than the audit size")
    in_f, pi_f = draw_flip_check(h50)
    in_a, pi_a = draw_active(h50, in_f)
    drawn = in_f | in_a
    rows = h50[drawn].reset_index(drop=True)
    key = pd.DataFrame(
        {
            "id": ["x" + sampling.hash_hex(config.PURPOSES["sheet_id"], f"{salt}|{k}")[:12] for k in rows.item_key],
            "item_key": rows.item_key,
            "part": np.where(in_f[drawn], "F", "A"),
            "pi": (1 - (1 - pi_f) * (1 - pi_a))[drawn],
            "f": rows.f.astype(float),
            "tie": rows.tie.astype(int),
            **{f"order_{a}": [author_order(salt, a, k) for k in rows.item_key] for a in config.AUTHORS},
        }
    )
    return key.sort_values("id").reset_index(drop=True)


def sheet_csv(key: pd.DataFrame, author: str, texts: build_requests.Texts) -> str:
    """Return one author's blinded sheet as CSV text, in that author's answer orders."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(SHEET_COLUMNS)
    for item_key, sheet_id, order in zip(key.item_key, key.id, key[f"order_{author}"], strict=True):
        instruction, chosen, rejected = texts[item_key]
        a, b = (chosen, rejected) if order == "o1" else (rejected, chosen)
        w.writerow([sheet_id, instruction, a, b, QUESTION, ""])
    return buf.getvalue()


def write_and_hash(path: Path, text: str) -> str:
    """Write UTF-8 text as given and return the file's SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="")
    return file_sha256(path)


def audit_manifest(census_dir: Path, outputs: dict[str, str], n_pairs: int) -> dict[str, JSON]:
    """Return the audit manifest; it holds no census result."""
    git = provenance.git_state(CODE_FILES)
    return {
        "run_id": config.AUDIT_RUN,
        "kind": "audit",
        "census_run_id": census_dir.name,
        "census_raw_sha256": file_sha256(census_dir / "raw.jsonl"),
        "census_requests_sha256": file_sha256(census_dir / "requests.jsonl"),
        "created_utc": openrouter.utc_stamp(),
        "git": {k: git[k] for k in ("commit", "dirty", "code_uncommitted")},
        "code_sha256": {p: file_sha256(config.ROOT / p) for p in CODE_FILES},
        "prompt_sha256": build_requests.sha256_text(config.PROMPT),
        "authors": list(config.AUTHORS),
        "n_pairs": n_pairs,
        "outputs_sha256": outputs,
    }


def write_audit(census_dir: Path, audit_dir: Path, key: pd.DataFrame, texts: build_requests.Texts, salt: str) -> None:
    """Write the sheets, instructions, key, salt and manifest into a new folder, then move it to ``audit_dir``."""
    audit_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp = audit_dir.parent / f".{audit_dir.name}-{secrets.token_hex(4)}"
    tmp.mkdir()
    try:
        out = {
            f"sheets/{a}.csv": write_and_hash(tmp / "sheets" / f"{a}.csv", sheet_csv(key, a, texts))
            for a in config.AUTHORS
        }
        out["INSTRUCTIONS.txt"] = write_and_hash(tmp / "INSTRUCTIONS.txt", instructions_text())
        out["key/key.csv"] = write_and_hash(tmp / "key" / "key.csv", key.to_csv(index=False, lineterminator="\n"))
        out["key/salt.txt"] = write_and_hash(tmp / "key" / "salt.txt", salt + "\n")
        build_requests.write_json(tmp / "manifest.json", audit_manifest(census_dir, out, len(key)))
        tmp.rename(audit_dir)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def load_texts(pairs: pd.DataFrame, item_keys: list[str]) -> build_requests.Texts:
    """Return the drawn pairs' texts from the pinned data; raise ValueError if one is missing or differs in length."""
    ranked, _ = ultrafeedback.load_ranked_pairs()
    rows = ranked.set_index("uf:" + ranked.prompt_id).reindex(item_keys)
    census = pairs.set_index("item_key").loc[item_keys]
    if not np.array_equal(rows[["lc", "lr"]].to_numpy(float), census[["lc", "lr"]].to_numpy(float)):
        raise ValueError("the pinned UltraFeedback texts do not match the census items")
    return build_requests.texts_for(ranked, item_keys)


def main() -> None:
    """Draw the audit from ``config.CENSUS_RUN`` into ``runs/<config.AUDIT_RUN>``; no census result is printed."""
    census_dir, audit_dir = config.RUNS / config.CENSUS_RUN, config.RUNS / config.AUDIT_RUN
    try:
        if audit_dir.exists():
            raise ValueError(f"{audit_dir} exists: an audit is drawn once; set a new config.AUDIT_RUN to draw another")
        check_census_complete(census_dir)
        pairs = census_verdicts.load_pairs(census_dir)
        salt = secrets.token_hex(16)
        key = draw_key(pairs, salt)
        write_audit(census_dir, audit_dir, key, load_texts(pairs, key.item_key.tolist()), salt)
    except ValueError as e:
        sys.exit(f"draw_audit: {e}")
    print(f"draw_audit: read {audit_dir}/INSTRUCTIONS.txt; the sheets are in {audit_dir}/sheets/")
    print(f"draw_audit: nobody opens {audit_dir}/key/ before all three sheets are labelled")


if __name__ == "__main__":
    main()
