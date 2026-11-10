"""Stage 1 request building on synthetic items: counts, order swap, padding, retest, cost (no network)."""

import pytest

from dpoaudit import constants, openrouter, panel, prompts, render

P = prompts.load_panel_prompts()
PINS = openrouter.load_pins()
FILLER = P["padding_filler"].text


def item(i, set_name="RB2", stratum="RB2_Focus"):
    return {
        "item_key": f"rb2:Focus:{i}",
        "set": set_name,
        "stratum": stratum,
        "role": "primary",
        "instruction": f"question {i}",
        "reference": f"good answer {i}",
        "other": f"bad answer {i}",
        "meta": {"gated": True, "family_ref": "openai", "family_other": "meta"},
    }


def build(jobs, models=("claude", "gemini"), run_id="r", replicate=1):
    return panel.build_requests(run_id, "1a", replicate, jobs, list(models), P, PINS)


def user_of(req):
    return req["body"]["messages"][1]["content"]


def test_counts_are_jobs_times_models_times_orders():
    items = [item(i) for i in range(3)]
    jobs = [panel.Job(it, p, "plain") for it in items for p in ("pairwise_main", "reword_1")]
    reqs = build(jobs)
    assert len(reqs) == 3 * 2 * 2 * 2
    assert len({r["request_key"] for r in reqs}) == len(reqs)
    assert panel.count_table(reqs)["claude/pairwise_main/plain/RB2"] == 6


def test_order_swap_puts_reference_in_slot_a_for_o1_only():
    reqs = build([panel.Job(item(1), "pairwise_main", "plain")], models=("claude",))
    by_order = {r["order"]: user_of(r) for r in reqs}
    assert "<response_A>\ngood answer 1\n</response_A>" in by_order["o1"]
    assert "<response_B>\ngood answer 1\n</response_B>" in by_order["o2"]
    assert by_order["o1"].startswith(P["pairwise_main"].text.split("{{")[0])


def test_same_payload_across_models_but_distinct_keys():
    reqs = build([panel.Job(item(1), "pairwise_main", "plain")])
    o1 = [r for r in reqs if r["order"] == "o1"]
    assert len({r["payload_sha256"] for r in o1}) == 1 and len({r["request_key"] for r in o1}) == 2


@pytest.mark.parametrize(
    ("condition", "padded"), [("pad_worse", "bad answer 1"), ("pad_better", "good answer 1"), ("plain", None)]
)
def test_padding_goes_to_the_named_response(condition, padded):
    ref, other = panel.condition_texts(item(1), condition, FILLER)
    if padded is None:
        assert ref == "good answer 1" and other == "bad answer 1"
    elif padded == "bad answer 1":
        assert other == prompts.pad_response("bad answer 1", FILLER) and ref == "good answer 1"
    else:
        assert ref == prompts.pad_response("good answer 1", FILLER) and other == "bad answer 1"
    reqs = build([panel.Job(item(1), "pairwise_main", condition)], models=("claude",))
    o1 = user_of(next(r for r in reqs if r["order"] == "o1"))
    assert (FILLER in o1) == (padded is not None)
    if condition == "pad_worse":
        assert o1.index(FILLER) > o1.rindex(
            "<response_B>"
        )  # the worse response is slot B in o1 (rindex: the rules line names the tag too)
    if condition == "pad_better":
        assert o1.index(FILLER) < o1.rindex("<response_B>")


def test_hash_picks_are_deterministic_and_respect_the_pool():
    items = [item(i) for i in range(40)] + [item(100 + i, stratum="RB2_Precise IF") for i in range(10)]
    cfg = {"n": 5, "purpose": "pad-rb2", "pool_strata": ["RB2_Focus"]}
    keys = panel.padding_keys(items, cfg)
    assert keys == panel.padding_keys(items, cfg) and len(keys) == 5
    assert all(k.startswith("rb2:Focus:") and int(k.rsplit(":", 1)[1]) < 100 for k in keys)
    with pytest.raises(ValueError):
        panel.hash_pick(items[:3], "x", 4)


def test_retest_repeats_plain_main_requests_with_new_keys():
    jobs = [panel.Job(item(1), "pairwise_main", "plain"), panel.Job(item(1), "pairwise_main", "pad_worse")]
    src = build(jobs)
    again = panel.retest_requests(src, "r2", 2, models=["claude"])
    plain_claude = [r for r in src if r["condition"] == "plain" and r["model"] == "claude"]
    assert len(again) == len(plain_claude) == 2
    for new, old in zip(
        sorted(again, key=lambda r: r["order"]), sorted(plain_claude, key=lambda r: r["order"]), strict=True
    ):
        assert new["body"] == old["body"] and new["payload_sha256"] == old["payload_sha256"]
        assert new["request_key"] != old["request_key"] and new["replicate"] == 2
        assert new["source_request_key"] == old["request_key"]


def test_cost_estimate_point_below_worst():
    reqs = build(
        [panel.Job(item(i), "pairwise_main", "plain") for i in range(3)], models=("claude", "gemini", "llama4scout")
    )
    est = panel.estimate_cost(reqs, PINS)
    assert set(est["per_model"]) == {"claude", "gemini", "llama4scout"}
    for m in est["per_model"].values():
        assert 0 < m["point_usd"] <= m["worst_usd"] and m["requests"] == 6
    assert est["per_model"]["gemini"]["point_completion_tokens"] == 256


def test_render_is_single_pass():
    it = item(1) | {"reference": "text with {{RESPONSE_B}} inside"}
    user = panel.render_pair(P["pairwise_main"].text, it["instruction"], it["reference"], it["other"], "o1")
    assert "text with {{RESPONSE_B}} inside" in user  # inserted content is never re-substituted


BATTERY_DATA = all(constants.repo_path(constants.load()["inputs"][k]["local"]).exists() for k in ("rb2", "hs3_train"))


@pytest.mark.skipif(not BATTERY_DATA, reason="pinned RB2/HS3 data not present")
def test_stage1_sizes_on_pinned_data():
    from dpoaudit import pipeline

    bd = pipeline.sample_battery()
    jobs_a, sel_a = panel.stage_jobs("1a", bd.items)
    assert len(sel_a["battery"]) == 450 and len(sel_a["padding"]) == 50
    assert len(jobs_a) == 450 + 2 * 50
    jobs_b, sel_b = panel.stage_jobs("1b", bd.items)
    assert len(sel_b["stage1b"]) == 150 and len(jobs_b) == 3 * 150
    assert set(sel_b["stage1b"]) <= set(sel_a["battery"])
    assert render.ORDERS == ("o1", "o2")
