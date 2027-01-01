"""Settings of the eval step: the benchmark judges and where their logs go."""

import audit_dpo.config
from audit_dpo import openai_api, openrouter

EVAL = audit_dpo.config.RUNS_DIR / "eval"  # the judge calls' logs and the per-prompt tables
WORKERS = 16  # calls in flight per judge, as the panel

# The benchmark judges: GPT-4o gives the main numbers but is retired, and GPT-6 Luna judges in its place; DeepSeek V4.1
# Flash and Hy4 Flash are outside OpenAI, the panel's families and Qwen.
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
    "gpt-6-luna": {
        "model": "gpt-6-luna",  # its only id: OpenAI gives it no dated snapshot
        "service_tier": "flex",  # half of Standard's prices; it may answer 429 when it has no capacity
        # USD per million tokens on Flex; cache_write is input written to the prompt cache for its default 30 minutes
        "prices": {"input": 0.05, "cached_input": 0.005, "cache_write": 0.0625, "output": 0.25},
        "served_models": ("gpt-6-luna",),
        "options": {"reasoning_effort": "none", "store": False},  # no reasoning tokens, no stored completion
    },
    "hy4-flash": {
        "model": "tencent/hy4-flash",
        "endpoint": "pearl-research/fp8",
        "max_price": {"prompt": "0.05", "completion": "0.2"},
        # replies name the alias; OpenRouter lists this endpoint as serving the 2026-11-16 snapshot
        "served_models": ("tencent/hy4-flash", "tencent/hy4-flash-20261116"),
        "served_provider": "Pearl Research",
        "options": {"reasoning": {"effort": "none"}},  # its non-thinking mode, so AlpacaEval gets one token
    },
}
# The module each judge's pin and calls go through: OpenRouter, or OpenAI's own API.
API = {"gpt-4o": openrouter, "deepseek-v4.1-flash": openrouter, "gpt-6-luna": openai_api, "hy4-flash": openrouter}
# OpenAI shuts gpt-4o-2024-08-06 down on 2027-01-14; the pinned Azure route's own date was not found. GPT-4o's logged
# calls are still scored, but none is sent.
RETIRED = ("gpt-4o",)
# The models whose Arena-Hard-Auto replies are judged and scored; the others' are left in runs/. It is judged last:
# judge.py sends a model's calls only once every run of that model has its replies and no other call on them is owed
# (docs/overview.md, Next steps). A model is added here by the team's decision.
ARENA_HARD_MODELS: tuple[str, ...] = ("qwen3-0.6b", "qwen3-1.7b", "qwen3-8b")
# AlpacaEval asks for one token and reads its top 5 logprobs at temperature 1 (weighted_alpaca_eval_gpt4_turbo's
# configs.yaml); at temperature 0, GPT-6 Luna returns only the chosen token's. It writes three hidden tokens before the
# one AlpacaEval reads, so its cap is 4: OpenAI refuses a cap of 1 or 2, and 3 leaves no visible token.
ALPACA_EVAL_JUDGES = {
    name: API[name].Judge(
        **pin | {"options": pin["options"] | {"logprobs": True, "top_logprobs": 5}},
        max_tokens=4 if name == "gpt-6-luna" else 1,
        sampling={"temperature": 1, "top_p": 1},
    )
    for name, pin in JUDGES.items()
}
# MT-Bench writes its reasons, then a [[rating]] (FastChat's common.py: temperature 0, at most 2,048 tokens).
MT_BENCH_JUDGES = {
    name: API[name].Judge(**pin, max_tokens=2048, sampling={"temperature": 0}) for name, pin in JUDGES.items()
}
# Arena-Hard-Auto v0.1 answers the question itself, compares, then gives a [[verdict]] (judge_config.yaml: temperature
# 0, at most 4,096 tokens; gen_judgment.py sends no other setting).
ARENA_HARD_JUDGES = {
    name: API[name].Judge(**pin, max_tokens=4096, sampling={"temperature": 0}) for name, pin in JUDGES.items()
}
BENCHMARK_JUDGES = {"alpaca_eval": ALPACA_EVAL_JUDGES, "mt_bench": MT_BENCH_JUDGES, "arena_hard": ARENA_HARD_JUDGES}
BENCHMARK_NAMES = {  # each benchmark's name and its score's, for the figures
    "alpaca_eval": ("AlpacaEval 2", "LC win rate"),
    "mt_bench": ("MT-Bench", "score 1–10"),
    "arena_hard": ("Arena-Hard", "win rate"),
}

MAIN_JUDGE = "gpt-6-luna"  # gives the main numbers: the figures list it first and draw it filled, the others hollow
JUDGE_NAMES = {  # each judge's name for legends and its short name for table headers
    "gpt-4o": ("GPT-4o", "GPT-4o"),
    "deepseek-v4.1-flash": ("DeepSeek V4.1 Flash", "DeepSeek"),
    "gpt-6-luna": ("GPT-6 Luna", "Luna"),
    "hy4-flash": ("Hy4 Flash", "Hy4"),
}
