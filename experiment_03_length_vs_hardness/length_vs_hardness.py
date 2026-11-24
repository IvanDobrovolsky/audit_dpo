"""Answer length in characters against three notions of difficulty: model loss, GPT-4 score gap, human preference.

Run: nice .venv/bin/python -B -m experiment_03_length_vs_hardness.length_vs_hardness
"""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import audit_dpo.config
from audit_dpo import results, ultrafeedback
from audit_dpo.config import JSON
from experiment_03_length_vs_hardness import config

OUT = config.RESULTS / "length_vs_hardness.json"
ORDERINGS = {
    "Qwen2.5-7B": "selector",
    "Gemma": "selector_gemma",
    "Llama": "selector_llama",
    "Mistral": "selector_mistral",
}


def r(x: float | None, nd: int = 4) -> float | None:
    """Round to ``nd`` digits; None stays None and NaN becomes None."""
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), nd)


def share(mask: pd.Series) -> float | None:
    """Return the share of true values, rounded; None for an empty series."""
    return r(mask.mean()) if len(mask) else None


def load_pairs() -> pd.DataFrame:
    """Return the ranked pairs with length, regime, and each Selective DPO ordering's margin and loss percentile."""
    pairs, _ = ultrafeedback.load_ranked_pairs()
    pairs["source"] = ultrafeedback.sources(pairs.instruction)  # stops if the raw UF files are missing
    pairs["regime"] = ultrafeedback.regime(pairs.source)
    pairs["total"] = pairs.lc + pairs.lr
    pairs["chosen_longer"] = np.where(pairs.lc == pairs.lr, np.nan, (pairs.lc > pairs.lr).astype(float))
    for name, key in ORDERINGS.items():
        sel = pd.read_csv(audit_dpo.config.input_path(key), usecols=["prompt_id", "learning_order"]).set_index(
            "prompt_id"
        )
        loss = sel.learning_order.reindex(pairs.prompt_id).to_numpy()
        p = np.exp(-loss)
        pairs[f"z_{name}"] = np.log(p / (1 - p))  # beta * margin toward the label
        pairs[f"pct_{name}"] = (
            pd.Series(loss).rank(pct=True, method="first").to_numpy() * 100
        )  # 0 = easiest, 100 = hardest
    return pairs


def uf_model_hardness(pairs: pd.DataFrame) -> dict[str, JSON]:
    """Return length and chosen-longer shares by model-loss percentile bin and by length decile, per ordering."""
    out = {}
    len_dec = pd.qcut(pairs.total, 10, labels=False)
    for name in ORDERINGS:
        pct, z = pairs[f"pct_{name}"], pairs[f"z_{name}"]
        hbin = np.minimum((pct // 5).astype(int), 19)  # 20 bins of 5 percentiles
        by_h = []
        for b in range(20):
            g = pairs[hbin == b]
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
                    "total_lo": int(pairs.total[m].min()),
                    "total_hi": int(pairs.total[m].max()),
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
            "spearman_abs_margin_vs_total": r(spearmanr(z.abs(), pairs.total).statistic),
            "spearman_margin_vs_total": r(spearmanr(z, pairs.total).statistic),
        }
    return out


def uf_label_hardness(pairs: pd.DataFrame) -> list[dict[str, JSON]]:
    """Return length and chosen-longer shares by GPT-4's score gap, chosen minus rejected (0 = tie = hardest call)."""
    gap = pairs.score_chosen - pairs.score_rejected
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
        g = pairs[m]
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


def hs3() -> dict[str, JSON]:
    """Return longer-preferred shares in HelpSteer3 train by |overall_preference| (0 = tie, 3 = much better)."""
    rows = []
    with gzip.open(audit_dpo.config.input_path("hs3_train"), "rt") as fh:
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


def compute() -> dict[Path, str]:
    """Return results/length_vs_hardness.json as text."""
    pairs = load_pairs()
    res = {
        "uf_n": len(pairs),
        "uf_regime_counts": pairs.regime.value_counts().to_dict(),
        "uf_model_hardness": uf_model_hardness(pairs),
        "uf_label_hardness": uf_label_hardness(pairs),
        "helpsteer3": hs3(),
    }
    return {OUT: results.as_text(res)}


def main() -> None:
    """Write results/length_vs_hardness.json."""
    files = compute()
    results.write(files)
    q = json.loads(files[OUT])["uf_model_hardness"]["Qwen2.5-7B"]
    out = OUT.relative_to(audit_dpo.config.REPO_ROOT)
    print(f"wrote {out}; Qwen Spearman(|margin|, length) = {q['spearman_abs_margin_vs_total']}")


if __name__ == "__main__":
    main()
