"""Length vs hardness, computed deterministically from released data (no training, no API calls, no randomness).

Three notions of "hard":
- Model-based (UltraFeedback-binarized): Selective DPO's released held-out validation loss, for all four reference
  model families (data/gao_*.csv). Higher loss = harder. Pairs are ranked into percentiles per ordering.
- Labeller-based (UltraFeedback-binarized): GPT-4's own score gap between the chosen and rejected answer
  (0 = tie = hardest call).
- Human-based (HelpSteer3 train): annotators' preference strength |overall_preference| (0 = tie, 3 = much better).

Lengths are character counts of the final answers. "Task" prompts are UltraFeedback's FLAN and FalseQA sources
(short, objective answers); "chat" prompts are Evol-Instruct, UltraChat and ShareGPT.

Usage (from the repo root):  nice .venv/bin/python -B experiment_03_length_vs_hardness/length_vs_hardness.py
Writes experiment_03_length_vs_hardness/results/length_vs_hardness.json.
"""

from __future__ import annotations

import glob
import gzip
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from dpoaudit import constants, frame

HERE = Path(__file__).resolve().parent  # experiment_03_length_vs_hardness/
ROOT = constants.REPO_ROOT  # data/ lives at the repo root
OUT = HERE / "results" / "length_vs_hardness.json"
ORDERINGS = {
    "Qwen2.5-7B": "selector",
    "Gemma": "selector_gemma",
    "Llama": "selector_llama",
    "Mistral": "selector_mistral",
}
RAW_UF = "data/hf/datasets/openbmb/UltraFeedback/40b436560ca83a8dba36114c22ab3c66e43f6d5e/*.jsonl"
TASK_SOURCES = {"flan", "false_qa"}


def r(x, nd=4):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), nd)


def share(mask: pd.Series) -> float | None:
    return r(mask.mean()) if len(mask) else None


def load_uf() -> pd.DataFrame:
    c = constants.load()["inputs"]
    fr = frame.build_frame(
        frame.load_uf(constants.repo_path(c["uf_binarized"]["local"])),
        frame.load_selector(constants.repo_path(c["selector"]["local"])),
    ).frame
    src = {}
    for f in sorted(glob.glob(str(ROOT / RAW_UF))):
        name = Path(f).stem
        with open(f) as fh:
            for line in fh:
                src.setdefault(json.loads(line)["instruction"], name)
    fr["source"] = fr.instruction.map(src)
    fr["regime"] = np.where(fr.source.isin(TASK_SOURCES), "task", "chat")
    fr["total"] = fr.lc + fr.lr
    fr["chosen_longer"] = np.where(fr.lc == fr.lr, np.nan, (fr.lc > fr.lr).astype(float))
    for name, key in ORDERINGS.items():
        sel = pd.read_csv(constants.repo_path(c[key]["local"]), usecols=["prompt_id", "learning_order"]).set_index(
            "prompt_id"
        )
        loss = sel.learning_order.reindex(fr.prompt_id).to_numpy()
        p = np.exp(-loss)
        fr[f"z_{name}"] = np.log(p / (1 - p))  # beta * margin toward the label
        fr[f"pct_{name}"] = (
            pd.Series(loss).rank(pct=True, method="first").to_numpy() * 100
        )  # 0 = easiest, 100 = hardest
    return fr


def uf_model_hardness(fr: pd.DataFrame) -> dict:
    out = {}
    len_dec = pd.qcut(fr.total, 10, labels=False)
    for name in ORDERINGS:
        pct, z = fr[f"pct_{name}"], fr[f"z_{name}"]
        hbin = np.minimum((pct // 5).astype(int), 19)  # 20 bins of 5 percentiles
        by_h = []
        for b in range(20):
            g = fr[hbin == b]
            gn = g[~g.tie]
            by_h.append(
                {
                    "bin": b,
                    "pct_lo": 5 * b,
                    "n": len(g),
                    "median_total": r(g.total.median(), 0),
                    "q25_total": r(g.total.quantile(0.25), 0),
                    "q75_total": r(g.total.quantile(0.75), 0),
                    "chosen_longer_all": share(gn.chosen_longer.dropna()),
                    "chosen_longer_chat": share(gn[gn.regime == "chat"].chosen_longer.dropna()),
                    "chosen_longer_task": share(gn[gn.regime == "task"].chosen_longer.dropna()),
                    "task_share": share(g.regime == "task"),
                    "tie_share": share(g.tie),
                }
            )
        by_len = []
        med_abs_all = float(z.abs().median())
        for d in range(10):
            m = len_dec == d
            g = pct[m]
            by_len.append(
                {
                    "decile": d + 1,
                    "n": int(m.sum()),
                    "total_lo": int(fr.total[m].min()),
                    "total_hi": int(fr.total[m].max()),
                    "band_E20": share(g <= 20),
                    "band_20_50": share((g > 20) & (g <= 50)),
                    "band_50_80": share((g > 50) & (g <= 80)),
                    "band_H20": share(g > 80),
                    "median_abs_z_rel": r(z[m].abs().median() / med_abs_all),
                    "share_against_label": share(z[m] < 0),
                }
            )
        out[name] = {
            "by_hardness": by_h,
            "by_length_decile": by_len,
            "spearman_abs_margin_vs_total": r(spearmanr(z.abs(), fr.total).statistic),
            "spearman_margin_vs_total": r(spearmanr(z, fr.total).statistic),
        }
    return out


def uf_label_hardness(fr: pd.DataFrame) -> list:
    gap = fr.score_chosen - fr.score_rejected
    bins = [
        ("tie (0)", gap == 0),
        ("0.5", gap == 0.5),
        ("1", gap == 1),
        ("1.5", gap == 1.5),
        ("2", gap == 2),
        ("2.5-3", (gap > 2) & (gap <= 3)),
        ("3.5-5", (gap > 3) & (gap <= 5)),
        ("> 5", gap > 5),
    ]
    rows = []
    for lab, m in bins:
        g = fr[m]
        rows.append(
            {
                "gap": lab,
                "n": int(m.sum()),
                "median_total": r(g.total.median(), 0),
                "chosen_longer_all": share(g.chosen_longer.dropna()),
                "chosen_longer_chat": share(g[g.regime == "chat"].chosen_longer.dropna()),
                "chosen_longer_task": share(g[g.regime == "task"].chosen_longer.dropna()),
                "share_in_qwen_H20": share(g["pct_Qwen2.5-7B"] > 80),
            }
        )
    return rows


def hs3() -> dict:
    p = sorted(glob.glob(str(ROOT / "data/hf/datasets/nvidia/HelpSteer3/*/preference/train.jsonl.gz")))[0]
    rows = []
    with gzip.open(p, "rt") as fh:
        for line in fh:
            d = json.loads(line)
            pref = int(d["overall_preference"])
            l1, l2 = len(d["response1"]), len(d["response2"])
            longer_preferred = None if pref == 0 or l1 == l2 else float((l1 > l2) == (pref < 0))
            rows.append(
                {"domain": d["domain"], "strength": abs(pref), "total": l1 + l2, "longer_preferred": longer_preferred}
            )
    df = pd.DataFrame(rows)
    out = {"n": len(df), "by_strength": []}
    for s in range(4):
        g = df[df.strength == s]
        row = {
            "strength": s,
            "n": len(g),
            "median_total": r(g.total.median(), 0),
            "longer_preferred_all": share(g.longer_preferred.dropna()),
        }
        for dom in ["general", "stem", "code", "multilingual"]:
            row[f"longer_preferred_{dom}"] = share(g[g.domain == dom].longer_preferred.dropna())
        out["by_strength"].append(row)
    return out


def main() -> None:
    fr = load_uf()
    res = {
        "note": "Deterministic; no training, no API calls. Lengths in characters. See the module docstring.",
        "uf_n": len(fr),
        "uf_regime_counts": fr.regime.value_counts().to_dict(),
        "uf_model_hardness": uf_model_hardness(fr),
        "uf_label_hardness": uf_label_hardness(fr),
        "helpsteer3": hs3(),
    }
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    q = res["uf_model_hardness"]["Qwen2.5-7B"]
    print(f"wrote {OUT.relative_to(ROOT)}; Qwen Spearman(|margin|, length) = {q['spearman_abs_margin_vs_total']}")


if __name__ == "__main__":
    main()
