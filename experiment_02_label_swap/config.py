"""Settings of Experiment 2: each method's pairs, where they are published, the bundle, the comparison, the judges."""

import audit_dpo.config
from audit_dpo import openrouter

DATA = audit_dpo.config.REPO_ROOT / "runs" / "exp2" / "data"  # a local copy of the published files
RUNS_DIR = audit_dpo.config.REPO_ROOT / "runs" / "exp2"  # rsync'd GPU run outputs
RESULTS = audit_dpo.config.REPO_ROOT / "experiment_02_label_swap" / "results"
TRAINING = audit_dpo.config.REPO_ROOT / "experiment_02_label_swap" / "training"  # the GPU host's code, packed as it is
BUNDLE = audit_dpo.config.REPO_ROOT / "runs" / "exp2" / "training_bundle.tar"  # training/ and dataset.json
TRAINING_SETS = "dpo-training-sets"  # on huggingface.co/auditdpo, one config per method
TRAINING_SETS_REVISION = "170c3d02551571b22eea2c667e5f73d2b1eb18e0"  # the commit publish.py logs; the bundle needs it
# The length-subsets column each method keeps; None keeps every pair.
METHODS = {
    "full_dpo": None,
    "selective_dpo": "in_easy50",
    "audit_dpo": None,
    "rand50_dpo": "in_rand50",
    "len50_dpo": "in_len50",
    "easylen50_dpo": "in_easylen50",
}
FLIPPED = "audit_dpo"  # the method that swaps the answers of the pairs the panel flips
# Agreement with Selective DPO's released difficulty scores (agreement.py).
SELECTIVE_DPO_ORDERS = {  # base model -> its pin in audit_dpo.config.INPUTS; Qwen2.5-7B's is the one Easy-50 uses
    "qwen-2.5-7b": "selector",
    "gemma": "selector_gemma",
    "llama": "selector_llama",
    "mistral": "selector_mistral",
}
PRIMARY_ORDER = "qwen-2.5-7b"
PER_PAIR_LOSSES = {  # under RUNS_DIR/<model>/: the 2-fold held-out loss is Selective DPO's measure, the other secondary
    "heldout_2fold": "hardness_2fold/seed42/pair_losses_heldout.parquet",
    "online_full_dpo": "full_dpo/seed42/pair_losses_train.parquet",
}
TRAINED_MODELS = ("qwen3-0.6b", "qwen3-1.7b")
ARMS = ("sft", *METHODS)  # generate.py answers the benchmarks with the SFT model and every method's
SEEDS = (42,)  # as training/config.py
EVAL = RUNS_DIR / "eval"  # the judge calls' logs and the per-prompt tables
BENCHMARKS_REPO = "benchmarks"  # on huggingface.co/auditdpo: the pulled replies, the judge logs and the scored tables
WORKERS = 16  # calls in flight per judge, as the panel
# The smoke run's calls, each on a stand-in reply: AlpacaEval items 0 and 3 put the reply first and second
# (alpaca_eval.switched), MT-Bench 81 (writing) and 101 (reasoning) grade without and with a reference, and Arena-Hard's
# shortest question (with gpt-4-0314's answer) is judged in both games, the baseline first and then the reply first.
SMOKE = ("alpaca_0000", "alpaca_0003", "mt_81", "mt_101", "b73a766af676460dabf4a58788c10b29")
BOOTSTRAP_REPLICATES = 2000  # resamples with replacement (pairs, or benchmark prompts), as in Experiment 1
BOOTSTRAP_SEED = 20261129  # fixed before any DPO result exists
# The PAP's arm comparisons on the benchmarks, each an arm minus its baseline (comparison.py): Q2 sets Audit
# DPO against DPO and against Selective DPO, Q3 Len-50 and Easy-Len-50 against Selective DPO.
COMPARISONS = {
    "Q2": (("audit_dpo", "full_dpo"), ("audit_dpo", "selective_dpo")),
    "Q3": (("len50_dpo", "selective_dpo"), ("easylen50_dpo", "selective_dpo")),
}

# The benchmark judges (team, 2026-11-29): GPT-4o and xAI's Grok; which gives the main numbers goes in docs/plan.md
# before any result. Both endpoints keep no data and list logprobs at the list price (read 2026-11-29). The Grok is
# 4.20, as AlpacaEval needs a one-token answer and Grok 4.7 always reasons first (mandatory on OpenRouter). Whether
# Azure takes max_tokens and the names replies give are checked by a small paid run before the full one.
JUDGES = {
    "gpt-4o": {
        "model": "openai/gpt-4o-2024-08-06",
        "endpoint": "azure",
        "max_price": {"prompt": "2.5", "completion": "10"},
        "served_models": ("openai/gpt-4o-2024-08-06",),
        "served_provider": "Azure",
        "options": {},
    },
    "grok-4.20": {
        "model": "x-ai/grok-4.20",
        "endpoint": "xai/zdr",
        "max_price": {"prompt": "1.25", "completion": "2.5"},
        "served_models": ("x-ai/grok-4.20", "x-ai/grok-4.20-20260309"),
        "served_provider": "xAI",
        "options": {"reasoning": {"enabled": False}},  # optional for 4.20, and off
    },
}
# AlpacaEval asks for one token and reads its logprobs (weighted_alpaca_eval_gpt4_turbo's configs.yaml); its
# temperature does not matter, as the logprobs are read, not a sample.
ALPACA_EVAL_JUDGES = {
    name: openrouter.Judge(
        **pin | {"options": pin["options"] | {"logprobs": True, "top_logprobs": 5}},
        max_tokens=1,
        sampling={"temperature": 1, "top_p": 1},
    )
    for name, pin in JUDGES.items()
}
# MT-Bench writes its reasons, then a [[rating]] (FastChat's common.py: temperature 0, at most 2,048 tokens).
MT_BENCH_JUDGES = {
    name: openrouter.Judge(**pin, max_tokens=2048, sampling={"temperature": 0}) for name, pin in JUDGES.items()
}
# Arena-Hard-Auto v0.1 answers the question itself, compares, then gives a [[verdict]] (judge_config.yaml: temperature
# 0, at most 4,096 tokens; gen_judgment.py sends no other setting).
ARENA_HARD_JUDGES = {
    name: openrouter.Judge(**pin, max_tokens=4096, sampling={"temperature": 0}) for name, pin in JUDGES.items()
}
BENCHMARK_JUDGES = {"alpaca_eval": ALPACA_EVAL_JUDGES, "mt_bench": MT_BENCH_JUDGES, "arena_hard": ARENA_HARD_JUDGES}
