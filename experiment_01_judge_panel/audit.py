"""Draw the author audit from the complete panel run into identical blinded sheets and a key; read the labels back."""

from __future__ import annotations

import csv
import io
import secrets
import shutil
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

import audit_dpo.config
from audit_dpo import sampling, ultrafeedback
from experiment_01_judge_panel import active_ppi, config, panel

SHEET_COLUMNS = ["id", "instruction", "response_A", "response_B", "label"]
LABELS = ("A", "B")
Labels = dict[str, dict[str, str]]  # author -> sheet id -> A or B


def complete_pairs(panel_dir: Path, items: pd.DataFrame) -> pd.DataFrame:
    """Return the panel run's pair table; raise ValueError if a job is still open."""
    codes = panel.load_codes(panel_dir, items.item_key.tolist())
    if panel.open_jobs(codes):
        raise ValueError(f"the panel run in {panel_dir} is not complete: run panel.py again, then draw the audit")
    return panel.pair_table(items, codes)


def draw_flip_check(h50: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return Part F as a mask over H50, drawn uniformly by hash rank from the Reversed pairs, and each pair's pi_F."""
    is_reversed = (h50.cls == panel.REVERSED).to_numpy()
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


def sheet_ids(n: int) -> list[str]:
    """Return ``n`` distinct random sheet ids; they are kept only in the key."""
    ids: list[str] = []
    while len(ids) < n:
        i = "x" + secrets.token_hex(6)
        if i not in ids:
            ids.append(i)
    return ids


def draw_key(pairs: pd.DataFrame) -> pd.DataFrame:
    """Draw Parts F and A from H50 and return the key, one row per drawn pair with its random order, by sheet id."""
    h50 = pairs[pairs.part == audit_dpo.config.H50].reset_index(drop=True)
    if len(h50) < config.N_FLIP_CHECK + config.N_ACTIVE:
        raise ValueError("H50 has fewer pairs than the audit size")
    in_f, pi_f = draw_flip_check(h50)
    in_a, pi_a = draw_active(h50, in_f)
    drawn = in_f | in_a
    rows = h50[drawn].reset_index(drop=True)
    key = pd.DataFrame(
        {
            "id": sheet_ids(len(rows)),
            "item_key": rows.item_key,
            "part": np.where(in_f[drawn], "F", "A"),
            "pi": (1 - (1 - pi_f) * (1 - pi_a))[drawn],
            "f": rows.f.astype(float),
            "tie": rows.tie.astype(int),
            "order": [secrets.choice(config.ORDERS) for _ in range(len(rows))],  # o1 puts UF-chosen in slot A
        }
    )
    return key.sort_values("id").reset_index(drop=True)


def sheet_csv(key: pd.DataFrame, texts: panel.Texts) -> str:
    """Return the blinded sheet as CSV text, each pair in its order from the key."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(SHEET_COLUMNS)
    for item_key, sheet_id, order in zip(key.item_key, key.id, key.order, strict=True):
        instruction, chosen, rejected = texts[item_key]
        a, b = (chosen, rejected) if order == config.CHOSEN_FIRST else (rejected, chosen)
        w.writerow([sheet_id, instruction, a, b, ""])
    return buf.getvalue()


def write_text(path: Path, text: str) -> None:
    """Write UTF-8 text as given, creating the folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="")


def write_audit(audit_dir: Path, key: pd.DataFrame, texts: panel.Texts) -> None:
    """Write one copy of the sheet per author and the key into a new folder, then move it to ``audit_dir``."""
    audit_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp = audit_dir.parent / f".{audit_dir.name}-{secrets.token_hex(4)}"
    tmp.mkdir()
    try:
        sheet = sheet_csv(key, texts)
        for a in config.AUTHORS:
            write_text(tmp / "sheets" / f"{a}.csv", sheet)
        write_text(tmp / "key" / "key.csv", key.to_csv(index=False, lineterminator="\n"))
        tmp.rename(audit_dir)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def read_audit_key(audit_dir: Path) -> pd.DataFrame:
    """Return the audit key: each pair's sheet id, item_key, part, inclusion probability, f, tie and order."""
    return pd.read_csv(audit_dir / "key" / "key.csv", dtype={"id": str, "item_key": str, "part": str})


def read_author_labels(path: Path, ids: Sequence[str]) -> dict[str, str]:
    """Return an author's label by sheet id; raise ValueError unless every sheet id has exactly one A or B."""
    if not path.exists():
        raise ValueError(f"{path} is not back yet: every author's labels are needed")
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if Counter(r.get("id") for r in rows) != Counter(ids):
        raise ValueError(f"{path}: the ids differ from the sheet's (a row is missing, extra or repeated)")
    labels = {r["id"]: r.get("label") or "" for r in rows}
    bad = sorted(i for i, v in labels.items() if v not in LABELS)
    if bad:
        raise ValueError(f"{path}: {len(bad)} rows need a label of exactly A or B (ids {bad[:5]})")
    return labels


def read_labelled_audit(audit_dir: Path) -> tuple[pd.DataFrame, Labels]:
    """Return the key and every author's labels once each filled sheet is in labels/; else raise ValueError."""
    key_file = audit_dir / "key" / "key.csv"
    if not key_file.exists():
        raise ValueError(f"the audit labels are not back yet: {key_file} not found, so draw the audit first")
    key = read_audit_key(audit_dir)
    ids = key.id.tolist()
    return key, {a: read_author_labels(audit_dir / "labels" / f"{a}.csv", ids) for a in config.AUTHORS}


def main() -> None:
    """Draw the audit from runs/panel/ into runs/audit/; no panel result is printed."""
    try:
        if config.AUDIT_DIR.exists():
            raise ValueError(f"{config.AUDIT_DIR} exists: an audit is drawn once")
        items = panel.panel_pairs(ultrafeedback.load_ranked_pairs()[0])
        pairs = complete_pairs(config.PANEL_DIR, items)
        write_audit(config.AUDIT_DIR, draw_key(pairs), panel.texts_of(items))
    except ValueError as e:
        sys.exit(f"audit: {e}")
    print(
        f"audit: the sheets are in {config.AUDIT_DIR}/sheets/; label them as experiment_01_judge_panel/README.md says"
    )
    print(f"audit: nobody opens {config.AUDIT_DIR}/key/ before all three sheets are labelled")


if __name__ == "__main__":
    main()
