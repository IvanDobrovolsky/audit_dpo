"""Settings of the eval step: the benchmark judges and where their logs go."""

import audit_dpo.config
from audit_dpo import openrouter

EVAL = audit_dpo.config.RUNS_DIR / "eval"  # the judge calls' logs and the per-prompt tables
WORKERS = 16  # calls in flight per judge, as the panel

# The benchmark judges: GPT-4o gives the main numbers; DeepSeek V4.1 Flash is outside OpenAI, the panel's families
# and Qwen.
JUDGES = {
    "gpt-4o": {
        "model": "openai/gpt-4o-2024-08-06",
        "endpoint": "azure",
        "max_price": {"prompt": "2.5", "completion": "10"},
        "served_models": ("openai/gpt-4o-2024-08-06",),
        "served_provider": "Azure",
        "options": {},
    },
    "deepseek-v4.1-flash": {
        "model": "deepseek/deepseek-v4.1-flash-1214",
        "endpoint": "coreweave/fp8",
        "max_price": {"prompt": "0.15", "completion": "0.6"},
        "served_models": ("deepseek/deepseek-v4.1-flash-1214", "deepseek/deepseek-v4.1-flash-20261214"),
        "served_provider": "CoreWeave",
        "options": {"reasoning": {"effort": "none"}},  # its non-thinking mode, so AlpacaEval gets one token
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

MAIN_JUDGE = "gpt-4o"  # gives the main numbers: the figures list it first and draw it filled, every other judge hollow
JUDGE_NAMES = {  # each judge's name for legends and its short name for table headers
    "gpt-4o": ("GPT-4o", "GPT-4o"),
    "deepseek-v4.1-flash": ("DeepSeek V4.1 Flash", "DeepSeek"),
}
