"""Write results/length_difficulty.json: answer length against model loss, GPT-4 score gap and human preference."""

import gzip
import json
import logging
import math
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, JsonValue
from scipy.stats import spearmanr

import audit_dpo.config
import audit_dpo.log
from audit_dpo import ultrafeedback

logger = logging.getLogger(__name__)

OUT = audit_dpo.config.RESULTS / "length_difficulty.json"
ORDERINGS = {
    "Qwen2.5-7B": "selector",
    "Gemma": "selector_gemma",
    "Llama": "selector_llama",
    "Mistral": "selector_mistral",
}


def rounded(x: float, digits: int = 4) -> float | None:
    """Round to ``digits`` digits; NaN becomes None."""
    return None if math.isnan(x) else round(float(x), digits)


def share(mask: pd.Series) -> float | None:
    """Return the share of true values, rounded; None for an empty series."""
    return rounded(mask.mean())


def load_pairs() -> pd.DataFrame:
    """Return the ranked pairs with length, regime, and each Selective DPO ordering's margin and loss percentile."""
    pairs = ultrafeedback.load_ranked_pairs()
    pairs["regime"] = ultrafeedback.regime(ultrafeedback.sources(pairs.instruction))
    pairs["total"] = pairs.lc + pairs.lr
    pairs["chosen_longer"] = np.where(pairs.lc == pairs.lr, np.nan, (pairs.lc > pairs.lr).astype(float))
    for name, pin in ORDERINGS.items():
        selector = pd.read_csv(audit_dpo.config.INPUTS[pin].path, usecols=["prompt_id", "learning_order"])
        loss = selector.set_index("prompt_id").learning_order.reindex(pairs.prompt_id).to_numpy()
        p = np.exp(-loss)
        # the beta * margin whose DPO loss equals this loss, a mean over 3 seeds x 4 checkpoints, not one model's margin
        pairs[f"z_{name}"] = np.log(p / (1 - p))
        pairs[f"pct_{name}"] = pd.Series(loss).rank(pct=True, method="first").to_numpy() * 100  # 0 = easiest
    return pairs


def uf_model_difficulty(pairs: pd.DataFrame) -> dict[str, JsonValue]:
    """Return length and chosen-longer shares by model-loss percentile bin and by length decile, per ordering."""
    out = {}
    len_dec = pd.qcut(pairs.total, 10, labels=False)
    for name in ORDERINGS:
        pct, z = pairs[f"pct_{name}"], pairs[f"z_{name}"]
        difficulty_bin = np.minimum((pct // 5).astype(int), 19)  # 20 bins of 5 percentiles
        by_difficulty = []
        for b in range(20):
            group = pairs[difficulty_bin == b]
            non_tie = group[~group.tie]
            by_difficulty.append(
                {
                    "bin": b,
                    "pct_lo": 5 * b,
                    "n": len(group),
                    "median_total": rounded(group.total.median(), 0),
                    "q25_total": rounded(group.total.quantile(0.25), 0),
                    "q75_total": rounded(group.total.quantile(0.75), 0),
                    "chosen_longer_all": share(non_tie.chosen_longer.dropna()),
                    "chosen_longer_chat": share(non_tie[non_tie.regime == "chat"].chosen_longer.dropna()),
                    "chosen_longer_task": share(non_tie[non_tie.regime == "task"].chosen_longer.dropna()),
                    "task_share": share(group.regime == "task"),
                    "tie_share": share(group.tie),
                }
            )
        by_len = []
        med_abs_all = float(z.abs().median())
        for d in range(10):
            m = len_dec == d
            decile_pct = pct[m]
            by_len.append(
                {
                    "decile": d + 1,
                    "n": int(m.sum()),
                    "total_lo": int(pairs.total[m].min()),
                    "total_hi": int(pairs.total[m].max()),
                    "band_E20": share(decile_pct <= 20),
                    "band_20_50": share((decile_pct > 20) & (decile_pct <= 50)),
                    "band_50_80": share((decile_pct > 50) & (decile_pct <= 80)),
                    "band_H20": share(decile_pct > 80),
                    "median_abs_z_rel": rounded(z[m].abs().median() / med_abs_all),
                    "share_against_label": share(z[m] < 0),
                }
            )
        out[name] = {
            "by_difficulty": by_difficulty,
            "by_length_decile": by_len,
            "spearman_abs_margin_vs_total": rounded(spearmanr(z.abs(), pairs.total).statistic),
            "spearman_margin_vs_total": rounded(spearmanr(z, pairs.total).statistic),
        }
    return out


def uf_label_difficulty(pairs: pd.DataFrame) -> list[dict[str, JsonValue]]:
    """Return length and chosen-longer shares by GPT-4's score gap, chosen minus rejected (0 = tie = most difficult)."""
    gap = pairs.score_chosen - pairs.score_rejected
    # ranges up to each label, so the few gaps off the 0.5 grid (one pair has 1.3) fall in a bin too
    bins = [
        ("tie (0)", gap == 0),
        ("0.5", (gap > 0) & (gap <= 0.5)),
        ("1", (gap > 0.5) & (gap <= 1)),
        ("1.5", (gap > 1) & (gap <= 1.5)),
        ("2", (gap > 1.5) & (gap <= 2)),
        ("2.5-3", (gap > 2) & (gap <= 3)),
        ("3.5-5", (gap > 3) & (gap <= 5)),
        ("> 5", gap > 5),
    ]
    rows = []
    for label, m in bins:
        group = pairs[m]
        rows.append(
            {
                "gap": label,
                "n": int(m.sum()),
                "median_total": rounded(group.total.median(), 0),
                "chosen_longer_all": share(group.chosen_longer.dropna()),
                "chosen_longer_chat": share(group[group.regime == "chat"].chosen_longer.dropna()),
                "chosen_longer_task": share(group[group.regime == "task"].chosen_longer.dropna()),
                "share_in_qwen_H20": share(group["pct_Qwen2.5-7B"] > 80),
            }
        )
    return rows


class HelpSteer3Pair(BaseModel):
    """The fields of a HelpSteer3 preference line that the report reads; the others are ignored."""

    domain: Literal["general", "stem", "code", "multilingual"]
    response1: str
    response2: str
    overall_preference: int = Field(ge=-3, le=3)  # < 0: response1 is preferred


def hs3() -> dict[str, JsonValue]:
    """Return longer-preferred shares in HelpSteer3 train by |overall_preference| (0 = tie, 3 = much better)."""
    rows = []
    with gzip.open(audit_dpo.config.INPUTS["hs3_train"].path, "rt", encoding="utf-8") as lines:
        for line in lines:
            d = HelpSteer3Pair.model_validate(json.loads(line))
            pref, l1, l2 = d.overall_preference, len(d.response1), len(d.response2)
            longer_preferred = None if pref == 0 or l1 == l2 else float((l1 > l2) == (pref < 0))
            rows.append(
                {"domain": d.domain, "strength": abs(pref), "total": l1 + l2, "longer_preferred": longer_preferred}
            )
    df = pd.DataFrame(rows)
    out = {"n": len(df), "by_strength": []}
    for s in range(4):
        group = df[df.strength == s]
        row = {
            "strength": s,
            "n": len(group),
            "median_total": rounded(group.total.median(), 0),
            "longer_preferred_all": share(group.longer_preferred.dropna()),
        }
        for dom in ["general", "stem", "code", "multilingual"]:
            row[f"longer_preferred_{dom}"] = share(group[group.domain == dom].longer_preferred.dropna())
        out["by_strength"].append(row)
    return out


def report() -> str:
    """Return the text of results/length_difficulty.json."""
    pairs = load_pairs()
    res = {
        "uf_n": len(pairs),
        "uf_regime_counts": pairs.regime.value_counts().to_dict(),
        "uf_model_difficulty": uf_model_difficulty(pairs),
        "uf_label_difficulty": uf_label_difficulty(pairs),
        "helpsteer3": hs3(),
    }
    return json.dumps(res, indent=1, ensure_ascii=False) + "\n"


def main() -> None:
    """Compute the report and write it to results/."""
    OUT.write_bytes(report().encode("utf-8"))
    logger.info("wrote %s", OUT.relative_to(audit_dpo.config.REPO_ROOT).as_posix())


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
