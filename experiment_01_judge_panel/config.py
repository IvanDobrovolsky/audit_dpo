"""Settings of the judge panel: judges, prompt, census, run limits and the author audit."""

from __future__ import annotations

from dataclasses import dataclass, field

from audit_dpo import constants

ROOT = constants.REPO_ROOT
RUNS = ROOT / "runs"
RESULTS = ROOT / "experiment_01_judge_panel" / "results"
SEED = constants.load()["seed"]

CENSUS_RUN = "census-v1"  # a rebuild after a code change gets a new version here
AUDIT_RUN = "audit-v1"
WORDING_RUN = "wording-v1"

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
PROMPT_SHA256 = "f12d72cc4eccc21f040aef93192908780755ed4b8478a000b6d452937e3e7045"


@dataclass(frozen=True)
class Judge:
    """One judge: the model, its pinned OpenRouter endpoint and the request settings sent to it."""

    model: str
    canonical_slug: str
    returned_models: tuple[str, ...]
    endpoint: str
    returned_provider: str
    price_prompt: str
    price_completion: str
    context_tokens: int
    max_tokens: int
    sampling: dict[str, int | float] = field(default_factory=dict)
    reasoning: dict[str, bool | str] | None = None
    logprobs: bool = False
    top_logprobs: int | None = None
    quantizations: tuple[str, ...] | None = None
    zdr: bool = True


# Prices are USD per million tokens at the pinned endpoint, checked 2026-11-10.
JUDGES = {
    "claude": Judge(
        model="anthropic/claude-haiku-5.5",
        canonical_slug="anthropic/claude-haiku-5.5-20261007",
        returned_models=("anthropic/claude-haiku-5.5", "anthropic/claude-haiku-5.5-20261007"),
        endpoint="amazon-bedrock",  # zero data retention at the base price; Anthropic's own endpoint is not ZDR
        returned_provider="Amazon Bedrock",
        price_prompt="0.10",
        price_completion="0.50",
        context_tokens=1_000_000,
        max_tokens=16,
        # No Haiku 5.5 endpoint lists temperature, top_p, top_k or seed; a request sending one would match none.
        sampling={},
        reasoning={"enabled": False},
    ),
    "gemini": Judge(
        model="google/gemini-3.1-flash-lite",
        canonical_slug="google/gemini-3.1-flash-lite-20260507",
        returned_models=("google/gemini-3.1-flash-lite", "google/gemini-3.1-flash-lite-20260507"),
        endpoint="google-vertex/global",  # the half-price flex tier had poor uptime
        returned_provider="Google",
        price_prompt="0.25",
        price_completion="1.50",  # reasoning tokens are billed at the completion price
        context_tokens=1_048_576,
        max_tokens=256,  # thinking cannot be fully switched off for this model, so room is left for it
        sampling={"temperature": 0, "top_p": 1, "seed": 20261002},
        reasoning={"effort": "minimal"},
    ),
    "llama33": Judge(
        model="meta-llama/llama-3.3-70b-instruct",
        canonical_slug="meta-llama/llama-3.3-70b-instruct",
        returned_models=("meta-llama/llama-3.3-70b-instruct",),
        endpoint="akashml/fp8",  # ZDR and lists seed, top_k and logprobs; no bf16 endpoint is offered
        returned_provider="AkashML",
        price_prompt="0.20",
        price_completion="0.52",
        context_tokens=128_000,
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
OPENROUTER_FEE = "0.055"  # charged when credit is bought; the ledger adds it to every call
CHAT_OVERHEAD_TOKENS = 256  # [assumed] upper bound on chat-template tokens around the user message
KEY_ENV = "OPENROUTER_API_KEY"
KEY_FILE = "/etc/secrets/open-router"

# Point cost estimate: message bytes per prompt token and completion tokens, from the 2026-11-10 calls.
BYTES_PER_TOKEN = {"claude": "2.84", "gemini": "4.24", "llama33": "4.29"}
COMPLETION_TOKENS = {"claude": 4, "gemini": 1, "llama33": 2}

CENSUS_PARTS = ("H50", "E20")
FLIP_TIES = True  # the PAP's flip rule has no tie exception
GAP_BINS = (0, 1, 2, 4)

WORKERS = 8
MAX_ATTEMPTS = 6
TIMEOUT_S = 120
APPROVAL_MAX_HOURS = 24
CENSUS_CAP_USD = 80
STAGE_CAPS_USD = (0.15, 5, 25, 80)

AUTHORS = ("ivan", "keshav", "wen")
N_FLIP_CHECK = 50
N_ACTIVE = 50
ACTIVE_FLOOR = 0.8  # size = floor + (1 - floor) * s / mean(s); lower floors gave intervals that cover under 95%
BOOTSTRAP_REPLICATES = 2000

REWORDINGS: dict[str, str] = {}  # the two wording-check prompts, added once the team approves their text
WORDING_CAP_USD = 1

# Hash purposes fix every hash-drawn order and sample: never rename one after a run uses it.
PURPOSES = {
    "submit": "submit",
    "flip_check": "audit-flip-check",
    "active": "audit-active",
    "sheet_id": "audit-id",
    "sheet_order": "audit-order",
    "bootstrap": "audit-bootstrap",
}
