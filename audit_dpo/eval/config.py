"""Settings of the eval step: the benchmark judges, their logs, the smoke run and where the outputs are published."""

import audit_dpo.config
from audit_dpo import openrouter

EVAL = audit_dpo.config.RUNS_DIR / "eval"  # the judge calls' logs and the per-prompt tables
WORKERS = 16  # calls in flight per judge, as the panel
# The smoke run's calls, each on a stand-in reply: AlpacaEval items 0 and 3 put the reply first and second
# (alpaca_eval.switched), MT-Bench 81 (writing) and 101 (reasoning) grade without and with a reference, and Arena-Hard's
# shortest question (with gpt-4-0314's answer) is judged in both games, the baseline first and then the reply first.
SMOKE = ("alpaca_0000", "alpaca_0003", "mt_81", "mt_101", "b73a766af676460dabf4a58788c10b29")

# The benchmark judges: GPT-4o gives the main numbers; DeepSeek V3.1 is outside OpenAI, the panel's families and Qwen.
JUDGES = {
    "gpt-4o": {
        "model": "openai/gpt-4o-2024-08-06",
        "endpoint": "azure",
        "max_price": {"prompt": "2.5", "completion": "10"},
        "served_models": ("openai/gpt-4o-2024-08-06",),
        "served_provider": "Azure",
        "options": {},
    },
    "deepseek-v3.1": {
        "model": "deepseek/deepseek-chat-v3.1",
        "endpoint": "coreweave/fp8",
        "max_price": {"prompt": "0.5", "completion": "1.5"},
        "served_models": ("deepseek/deepseek-chat-v3.1",),
        "served_provider": "CoreWeave",
        "options": {"reasoning": {"enabled": False}},  # its non-thinking mode, so AlpacaEval gets one token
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
