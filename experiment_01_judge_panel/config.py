"""Settings of the judge panel: judges, prompt, run folders, budgets and the author audit."""

from __future__ import annotations

from dataclasses import dataclass, field

import audit_dpo.config

RUNS = audit_dpo.config.REPO_ROOT / "runs"
RESULTS = audit_dpo.config.REPO_ROOT / "experiment_01_judge_panel" / "results"
PANEL_DIR = RUNS / "panel"
AUDIT_DIR = RUNS / "audit"
WORDING_DIR = RUNS / "wording"

PROMPT = """<instruction>
{{INSTRUCTION}}
</instruction>

<response_A>
{{RESPONSE_A}}
</response_A>

<response_B>
{{RESPONSE_B}}
</response_B>

Which response better answers the instruction? Answer with the single letter A or B."""

CHOSEN_FIRST, REJECTED_FIRST = "o1", "o2"  # the answer orders: UF-chosen in slot A, UF-rejected in slot A
ORDERS = (CHOSEN_FIRST, REJECTED_FIRST)


@dataclass(frozen=True)
class Judge:
    """One judge: the model, its pinned OpenRouter endpoint and the request settings sent to it."""

    model: str
    returned_models: tuple[str, ...]
    endpoint: str
    returned_provider: str
    price_prompt: str
    price_completion: str
    max_tokens: int
    sampling: dict[str, int | float] = field(default_factory=dict)
    reasoning: dict[str, bool | str] | None = None
    logprobs: bool = False
    top_logprobs: int | None = None
    quantizations: tuple[str, ...] | None = None


# Prices are USD per million tokens at the pinned endpoint (2026-11-10); max_price sends these strings unchanged.
JUDGES = {
    "claude": Judge(
        model="anthropic/claude-haiku-5.5",
        returned_models=("anthropic/claude-haiku-5.5", "anthropic/claude-haiku-5.5-20261007"),
        endpoint="amazon-bedrock",  # zero data retention at the base price; Anthropic's own endpoint is not ZDR
        returned_provider="Amazon Bedrock",
        price_prompt="0.1",
        price_completion="0.5",
        max_tokens=16,
        # No Haiku 5.5 endpoint lists temperature, top_p, top_k or seed; a request sending one would match none.
        sampling={},
        reasoning={"enabled": False},
    ),
    "gemini": Judge(
        model="google/gemini-3.1-flash-lite",
        returned_models=("google/gemini-3.1-flash-lite", "google/gemini-3.1-flash-lite-20260507"),
        endpoint="google-vertex/global",  # the half-price flex tier had poor uptime
        returned_provider="Google",
        price_prompt="0.25",
        price_completion="1.5",  # reasoning tokens are billed at the completion price
        max_tokens=256,  # thinking cannot be fully switched off for this model, so room is left for it
        sampling={"temperature": 0, "top_p": 1, "seed": 20261002},
        reasoning={"effort": "minimal"},
    ),
    "llama": Judge(
        model="meta-llama/llama-3.3-70b-instruct",
        returned_models=("meta-llama/llama-3.3-70b-instruct",),
        endpoint="akashml/fp8",  # ZDR and lists seed, top_k and logprobs; no bf16 endpoint is offered
        returned_provider="AkashML",
        price_prompt="0.2",
        price_completion="0.52",
        max_tokens=16,
        sampling={
            "temperature": 0,
            "top_p": 1,
            "top_k": 0,
            "frequency_penalty": 0,
            "presence_penalty": 0,
            "repetition_penalty": 1,
            "seed": 20261002,
        },
        logprobs=True,
        top_logprobs=20,
        quantizations=("fp8",),
    ),
}
LLAMA_HF_PIN = "meta-llama/Llama-3.3-70B-Instruct@6f6073b423013f6a7d4d9f39144961bfbfbc386b"

API_URL = "https://openrouter.ai/api/v1/chat/completions"
KEY_ENV = "OPENROUTER_API_KEY"
KEY_FILE = "/etc/secrets/open-router"

PANEL_PARTS = (audit_dpo.config.H50, audit_dpo.config.E20)
FLIP_TIES = True  # the PAP's flip rule has no tie exception

BUDGET_USD = 80  # set the same limit on the OpenRouter key
WORKERS = 8
MAX_ATTEMPTS = 6
MAX_WAIT_S = 30  # the longest backoff between attempts
TIMEOUT_S = 120

AUTHORS = ("ivan", "keshav", "wen")
N_FLIP_CHECK = 50
N_ACTIVE = 50
ACTIVE_FLOOR = 0.8  # size = floor + (1 - floor) * s / mean(s); lower floors gave intervals that cover under 95%
BOOTSTRAP_REPLICATES = 2000
Z95 = 1.959963984540054  # the normal quantile of every 95% interval

REWORDINGS: dict[str, str] = {}  # the two wording-check prompts, added once the team approves their text
WORDING_BUDGET_USD = 1

# Hash purposes fix every hash-drawn sample: never rename one after a run uses it.
PURPOSES = {
    "flip_check": "audit-flip-check",
    "active": "audit-active",
    "bootstrap": "audit-bootstrap",
}
