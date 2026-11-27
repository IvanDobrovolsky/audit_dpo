"""Settings of Experiment 1: the three judges and their pins, the prompt, the data folders and the audit sizes."""

from pydantic import BaseModel, ConfigDict, JsonValue

import audit_dpo.config

FOLDER = audit_dpo.config.REPO_ROOT / "experiment_01_judge_panel"
ANSWERS = audit_dpo.config.INPUTS["panel"].path  # panel.parquet: every answer, published on Hugging Face
TABLES = {p.file: p.path for n, p in audit_dpo.config.INPUTS.items() if n in ("panel_pairs", "panel_audit")}
NEW_ANSWERS = audit_dpo.config.REPO_ROOT / "runs" / "panel"  # <judge>.jsonl: answers logged since, not published
LABELS = FOLDER / "labels"  # labels/<author>.csv and the audit key, labels/key.csv
RESULTS = FOLDER / "results"

PROMPT = """<instruction>
{{INSTRUCTION}}
</instruction>

<response_A>
{{RESPONSE_A}}
</response_A>

<response_B>
{{RESPONSE_B}}
</response_B>

Which response better answers the instruction? You must pick one, even if both are flawed.
Reply with only the letter A or B."""

REWORDINGS: dict[str, str] = {}  # the two wording-check prompts, added once the team approves their text

CHOSEN_FIRST, REJECTED_FIRST = "o1", "o2"  # UF-chosen in slot A, UF-rejected in slot A
ORDERS = (CHOSEN_FIRST, REJECTED_FIRST)
SLICES = (audit_dpo.config.H50, audit_dpo.config.E20)  # the slices the panel judges


class Judge(BaseModel):
    """One judge: its model, pinned endpoint and prices, the request settings, and what a reply from it must name."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    model: str
    endpoint: str
    max_price: dict[str, str]
    max_tokens: int
    served_models: tuple[str, ...]
    served_provider: str
    sampling: dict[str, int | float] = {}
    provider: dict[str, JsonValue] = {}  # extra provider routing
    options: dict[str, JsonValue] = {}  # extra request fields, sent last


# Prices are USD per million tokens at the pinned endpoint (2026-11-10); max_price sends these strings unchanged.
JUDGES = {
    "claude": Judge(
        model="anthropic/claude-haiku-5.5",
        endpoint="amazon-bedrock",  # zero data retention at the base price; Anthropic's own endpoint is not ZDR
        max_price={"prompt": "0.1", "completion": "0.5"},
        max_tokens=16,
        served_models=("anthropic/claude-haiku-5.5", "anthropic/claude-haiku-5.5-20261007"),
        served_provider="Amazon Bedrock",
        # No Haiku 5.5 endpoint lists temperature, top_p, top_k or seed; a request sending one would match none.
        options={"reasoning": {"enabled": False}},
    ),
    "gemini": Judge(
        model="google/gemini-3.1-flash-lite",
        endpoint="google-vertex/global",  # the half-price flex tier had poor uptime
        max_price={"prompt": "0.25", "completion": "1.5"},  # reasoning tokens are billed at the completion price
        max_tokens=256,  # thinking cannot be fully switched off for this model, so room is left for it
        served_models=("google/gemini-3.1-flash-lite", "google/gemini-3.1-flash-lite-20260507"),
        served_provider="Google",
        sampling={"temperature": 0, "top_p": 1, "seed": 20261002},
        options={"reasoning": {"effort": "minimal"}},
    ),
    "llama": Judge(
        model="meta-llama/llama-3.3-70b-instruct",
        endpoint="akashml/fp8",  # ZDR, lists seed, top_k and logprobs; the one 16-bit endpoint costs over 3x as much
        max_price={"prompt": "0.2", "completion": "0.52"},
        max_tokens=16,
        served_models=("meta-llama/llama-3.3-70b-instruct",),
        served_provider="AkashML",
        sampling={
            "temperature": 0,
            "top_p": 1,
            "top_k": 0,
            "frequency_penalty": 0,
            "presence_penalty": 0,
            "repetition_penalty": 1,
            "seed": 20261002,
        },
        provider={"quantizations": ["fp8"]},
        options={"logprobs": True, "top_logprobs": 20},
    ),
}

KEY_FILE = "/etc/secrets/open-router"  # the OpenRouter key, read by panel and wording; no environment variable
WORKERS = 16  # calls in flight per judge

FLIP_TIES = True  # the PAP's flip rule has no tie exception

AUTHORS = ("rater1", "rater2", "rater3")  # the three authors; who is who stays with the team
N_FLIP_CHECK = 50  # Part F: drawn from the H50 pairs the panel reverses
N_AUDIT = 100  # Part F and Part A together
ACTIVE_FLOOR = 0.8  # Part A's size = floor + (1 - floor) * s / mean(s); lower floors covered under 95%
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 7111479975638130211
