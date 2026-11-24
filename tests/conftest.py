"""Shared test fixtures: a 60-pair synthetic UltraFeedback frame and a fake judge."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from audit_dpo import frame, uf_source
from audit_dpo.hashspec import JSON
from panel import openrouter

# Pair kinds by frame rank: E20 is ranks 0-11, the middle 12-29, H50 30-59.
H50_PLAN = ["rev"] * 20 + ["conf"] * 4 + ["even"] * 3 + ["tie_rev"] * 2 + ["mute"]
E20_PLAN = ["conf"] * 8 + ["rev"] * 2 + ["even"] * 2
MID_PLAN = ["conf"] * 18


def _pair(i: int, kind: str) -> dict[str, str | float]:
    good, bad = f"answer {i} [[good]] " + "x" * (i % 7), f"answer {i} [[bad]] " + "y" * (i % 5)
    chosen, rejected = good, bad
    instruction = f"question {i}"
    tie = False
    if kind in ("rev", "tie_rev"):
        chosen, rejected = bad, good
        tie = kind == "tie_rev"
    elif kind == "even":
        chosen, rejected = f"answer {i} [[even]] a", f"answer {i} [[even]] bb"
    elif kind == "mute":
        instruction += " [[mute]]"
    return {
        "prompt_id": f"p{i:03d}",
        "instruction": instruction,
        "chosen_text": chosen,
        "rejected_text": rejected,
        "score_chosen": 8.0,
        "score_rejected": 8.0 if tie else 6.0,
    }


@pytest.fixture(scope="session")
def synthetic():
    """Return the synthetic frame and each pair's kind by prompt_id."""
    plan = E20_PLAN + MID_PLAN + H50_PLAN
    rows = [_pair(i, kind) for i, kind in enumerate(plan)]
    uf = pd.DataFrame(rows)
    uf["uf_row"] = range(len(uf))
    uf["lc"] = uf.chosen_text.str.len()
    uf["lr"] = uf.rejected_text.str.len()
    uf["identical_text"] = uf.chosen_text == uf.rejected_text
    # learning_order rises with rank and has the 0.<digits> form load_selector_df requires
    sel = pd.DataFrame({"prompt_id": uf.prompt_id, "learning_order": [f"0.{100 + i}1" for i in range(len(uf))]})
    n = len(uf)
    expected = {
        "n_rows_raw": n,
        "n_duplicated_ids": 0,
        "n_duplicated_rows": 0,
        "n_frame": n,
        "n_missing_from_selector": 0,
        "e20": int(0.2 * n),
        "h50": n // 2,
        "strata_expected": {},
    }
    fr = frame.build_frame(uf, frame.load_selector_df(sel), expected).frame
    return fr, dict(zip(uf.prompt_id, plan, strict=True))


@pytest.fixture(scope="session")
def annotations(synthetic):
    """Return synthetic ``build.uf_annotations`` output for the synthetic frame."""
    fr, _ = synthetic
    i = np.arange(len(fr))
    src = pd.Series(np.where(i % 2 == 0, "flan", "sharegpt"))
    ann = pd.DataFrame(
        {
            "source": src.to_numpy(),
            "regime": uf_source.regime(src).to_numpy(),
            "aspects_chosen": np.where(i % 3 == 0, 3.0, 4.5),
            "aspects_rejected": 4.0,
        },
        index=pd.Index(fr.prompt_id.to_numpy(), name="prompt_id"),
    )
    ann.iloc[1, ann.columns.get_loc("aspects_rejected")] = np.nan
    return ann


def _slot(user: str, letter: str) -> str:
    # the last opening tag, since text above the block may also name <response_A> and <response_B>
    return user.rsplit(f"<response_{letter}>", 1)[1].split(f"</response_{letter}>")[0]


def fake_answer(judge: str, user: str) -> str:
    """Return the fake judge's raw output for one rendered user message.

    It picks the slot holding ``[[good]]``, else slot A; Llama answers unparseable text when ``[[mute]]`` appears.
    """
    if judge == "llama33" and "[[mute]]" in user:
        return "I cannot decide."
    a = _slot(user, "A")
    if "[[good]]" in a:
        return "A"
    if "[[good]]" in _slot(user, "B"):
        return "B"
    return "A"


def make_fake_post(pins: dict[str, openrouter.JudgePin]) -> openrouter.PostFn:
    """Return a ``post`` that answers as the fake judge from the pinned provider; a body must be one user message."""
    by_model = {p.model: p for p in pins.values()}

    def post(body: dict[str, JSON]) -> tuple[int, dict[str, str], dict[str, JSON], None]:
        pin = by_model[body["model"]]
        (message,) = body["messages"]
        assert message["role"] == "user"
        text = fake_answer(pin.key, message["content"])
        data = {
            "id": "gen-fake",
            "provider": pin.returned_provider,
            "model": pin.returned_models[0],
            "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 1, "cost": 0.0001},
        }
        return 200, {"content-type": "application/json"}, data, None

    return post
