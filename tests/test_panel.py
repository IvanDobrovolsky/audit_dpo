from audit_dpo import openrouter, panel, prompts

P = prompts.load_panel_prompts()
PINS = openrouter.load_pins()
JUDGES = panel.judges()


def test_requests_cover_every_judge_and_both_orders(synthetic, annotations):
    fr, _ = synthetic
    items, texts = panel.census_items(fr, P["pairwise_main"].text, annotations)
    jobs = [(k, "pairwise_main", 1) for k in items.item_key]
    rows = panel.build_requests("r", "census", jobs, texts, P, PINS, JUDGES)
    assert len({(r["item_key"], r["judge"], r["order"]) for r in rows}) == len(rows) == len(items) * len(JUDGES) * 2
    assert len({r["request_key"] for r in rows}) == len(rows)
    one = [r for r in rows if r["item_key"] == items.item_key[0] and r["order"] == "o1"]
    assert len({r["payload_sha256"] for r in one}) == 1  # every judge sees the same text
