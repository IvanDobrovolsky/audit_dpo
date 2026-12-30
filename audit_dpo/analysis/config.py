"""Settings of the analysis step: Selective DPO's difficulty orders, the bootstrap and the arm comparisons."""

# Agreement with Selective DPO's released difficulty scores (agreement.py).
SELECTIVE_DPO_ORDERS = {  # base model -> its pin in audit_dpo.config.INPUTS; Qwen2.5-7B's is the one Easy-50 uses
    "qwen-2.5-7b": "selector",
    "gemma": "selector_gemma",
    "llama": "selector_llama",
    "mistral": "selector_mistral",
}
PRIMARY_ORDER = "qwen-2.5-7b"
PRIMARY_LOSSES = "heldout_2fold"  # the per-pair losses (train/config.py) binned along PRIMARY_ORDER
BOOTSTRAP_REPLICATES = 2000  # resamples with replacement (pairs, or benchmark prompts), as in the panel
BOOTSTRAP_SEED = 20261129  # fixed before any DPO result exists
# The planned arm comparisons on the benchmarks, each an arm minus its baseline (comparison.py): Q2 sets Audit
# DPO against DPO and against Selective DPO, Q3 Len-50 and Easy-Len-50 against Selective DPO.
COMPARISONS = {
    "Q2": (("audit_dpo", "full_dpo"), ("audit_dpo", "selective_dpo")),
    "Q3": (("len50_dpo", "selective_dpo"), ("easylen50_dpo", "selective_dpo")),
    # Added after the first results (docs/overview.md, step 6): difficult pairs added back to Selective DPO's half.
    "post-hoc": (
        ("confirmed_dpo", "selective_dpo"),
        ("confirmedflipped_dpo", "audit_dpo"),
        ("confirmedflipped_dpo", "selective_dpo"),
        ("confirmedflipped_dpo", "confirmed_dpo"),
    ),
}
# The pairs whose differences' signs direction.py compares across the benchmarks, each an arm minus its baseline:
# decided 2026-12-29, after step 6's results (docs/overview.md, Next steps 1).
DIRECTION_PAIRS = (
    ("audit_dpo", "full_dpo"),
    ("audit_dpo", "selective_dpo"),
    ("confirmed_dpo", "selective_dpo"),
    ("confirmedflipped_dpo", "selective_dpo"),
    ("confirmedflipped_dpo", "confirmed_dpo"),
    ("confirmedflipped_dpo", "audit_dpo"),
)
# Step 6's reading (docs/overview.md), fixed before its two runs for one run only: their LC win rates with GPT-4o on
# Qwen3-1.7B at seed 42, against Audit and Selective DPO's there. No other size or seed is read until a rule is fixed.
READING_RUN = ("qwen3-1.7b", 42, "gpt-4o")  # model, seed and judge
READING_THRESHOLDS = {"audit_dpo": 18.651703, "selective_dpo": 20.418765}  # their LC win rates in that run
