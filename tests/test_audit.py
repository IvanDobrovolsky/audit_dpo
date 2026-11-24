import pandas as pd
import pytest

from audit_dpo import sampling
from panel import audit, load_config

JUDGES = ["claude", "gemini", "llama33"]
CFG = {
    "authors": ["ivan", "keshav", "wen"],
    "n_pairs": 12,
    "n_random_h50": 4,
    "n_reversed": 4,
    "n_confirmed_h50": 2,
    "purposes": {"random_h50": "r", "reversed": "v", "confirmed_h50": "c", "anchor": "a", "id": "i", "order": "o"},
}
SALT = "0" * 32


def pairs(n_h50_reversed=8, n_h50_other=8, n_e20_confirmed=4, n_e20_reversed=0):
    rows = []
    rows += [("H50", "Reversed", False)] * n_h50_reversed
    for i in range(n_h50_other):
        rows.append(("H50", "Contested" if i % 2 else "Confirmed", i == 0))
    rows += [("E20", "Confirmed", False)] * n_e20_confirmed
    rows += [("E20", "Reversed", False)] * n_e20_reversed
    out = []
    for i, (p, s, t) in enumerate(rows):
        code = {"Reversed": "R", "Confirmed": "C"}.get(s)
        verdicts = {f"{j}_{o}": code or ("C" if o == "o1" else "R") for j in JUDGES for o in ("o1", "o2")}
        out.append(
            {
                "item_key": f"uf:p{i}",
                "prompt_id": f"p{i}",
                "part": p,
                "status": s,
                "flip": p == "H50" and s == "Reversed",
                "tie": t,
                "lc": 5,
                "lr": 6,
                **verdicts,
            }
        )
    return pd.DataFrame(out)


def test_draw_takes_100_unique_pairs_with_opaque_ids(monkeypatch):
    cfg = load_config()["judge_panel"]["audit"]
    table = pairs(n_h50_reversed=100, n_h50_other=60, n_e20_confirmed=10, n_e20_reversed=50)
    table["tie"] = table.index % 2 == 0  # half the pairs are ties, so a wrong tie rule in any pool shows
    key = audit.draw(table, cfg, "E20", SALT, JUDGES)
    assert len(key) == 100 and key.item_key.is_unique and key.id.is_unique
    assert key.part.value_counts().to_dict() == {"reversed": 50, "random_h50": 40, "confirmed_h50": 5, "anchor": 5}
    h50 = table.item_key[table.part == "H50"].tolist()
    plain = sampling.draw(h50, cfg["purposes"]["random_h50"], cfg["n_random_h50"]).primary
    assert sorted(key.item_key[key.part == "random_h50"]) == sorted(plain)
    assert key[key.part == "reversed"].flip.all()
    assert (key[key.part == "confirmed_h50"].panel_status == "Confirmed").all()
    anchor = key[key.part == "anchor"]
    assert set(anchor.item_key) <= set(table.item_key[table.part == "E20"]) and not anchor.tie.any()
    assert (key.chosen_slot_ivan != key.chosen_slot_wen).any()
    assert key.equals(audit.draw(table, cfg, "E20", SALT, JUDGES))
    # ids depend on the secret salt and cannot be recomputed from the public seed
    assert set(audit.draw(table, cfg, "E20", "1" * 32, JUDGES).id).isdisjoint(key.id)
    assert {sampling.h(cfg["purposes"]["id"], k)[:12] for k in key.item_key}.isdisjoint(key.id)
    with pytest.raises(ValueError, match="an audit pool is too small") as e:
        audit.draw(pairs(n_h50_reversed=2), cfg, "E20", SALT, JUDGES)
    # an author may read the message, so it names no part and no count
    assert not any(ch.isdigit() for ch in str(e.value)) and "reversed" not in str(e.value)
    monkeypatch.setattr(sampling, "h", lambda *a, **k: "0" * 64)
    with pytest.raises(ValueError, match="collision"):
        audit.draw(table, cfg, "E20", SALT, JUDGES)


def label_all(key, pick):
    """Labels per author: ``pick(author, chosen_slot) -> letter`` on every row."""
    return {a: {i: pick(a, s) for i, s in zip(key.id, key[f"chosen_slot_{a}"], strict=True)} for a in CFG["authors"]}


def test_label_coding_majority_and_precision():
    key = audit.draw(pairs(), CFG, "E20", SALT, JUDGES)
    labels = label_all(key, lambda a, s: s)  # every author picks the UF-chosen text, whatever slot it is in
    labels["wen"][key.id[0]] = None
    codes = audit.code_labels(key, labels)
    assert (codes.ivan == "C").all() and codes.wen.isna().sum() == 1
    assert (audit.majority(codes, CFG["authors"]) == "C").all()
    split = pd.DataFrame({"a": ["C", "C", None], "b": ["R", "C", None], "c": [None, "R", "R"]})
    assert list(audit.majority(split, ["a", "b", "c"])) == [None, "C", "R"]
    s = audit.score(key, codes, CFG["authors"], JUDGES, n_boot=50, seed=1)
    assert s["precision_panel_reversed"]["p"] == 0.0  # the authors confirm every label the panel reversed
    assert s["agreement"]["authors"]["n_complete_units"] == 11
    assert "the 3 authors and the 3 judges" in s["agreement"]["authors_and_judges"]["coding"]
    assert s["random_h50_prefers_rejected"]["nontie"]["k"] == 0


def test_score_counts_judges_as_raters_and_compares_the_majority_with_each():
    key = audit.draw(pairs(), CFG, "E20", SALT, JUDGES)
    flip = key.flip.to_numpy()
    # the authors side with the panel: R on flip-list pairs, C elsewhere
    labels = {
        a: {
            i: (("B" if s == "A" else "A") if f else s)
            for i, s, f in zip(key.id, key[f"chosen_slot_{a}"], flip, strict=True)
        }
        for a in CFG["authors"]
    }
    s = audit.score(key, audit.code_labels(key, labels), CFG["authors"], JUDGES, n_boot=50, seed=1)
    assert s["precision_panel_reversed"]["p"] == 1.0
    authors = s["agreement"]["authors"]
    assert [authors[k]["value"] for k in ("fleiss_kappa", "krippendorff_alpha", "gwet_ac1")] == pytest.approx([1, 1, 1])
    # the judges follow the slot on Contested pairs, so they have no order-consistent verdict there
    contested = (key.panel_status == "Contested").sum()
    assert s["agreement"]["authors_and_judges"]["n_complete_units"] == len(key) - contested
    for j in JUDGES:
        assert s["majority_vs_judge"][j]["agreement"]["p"] == 1.0
        assert s["majority_vs_judge"][j]["cohen_kappa"]["value"] == pytest.approx(1.0)
    b = authors["bootstrap_95"]["gwet_ac1"]
    assert b["replicates"] > 0 and b["lo"] <= authors["gwet_ac1"]["value"] <= b["hi"]
    assert s["precision_set"]["rejected_longer"]["p"] == 1.0  # lr > lc on every synthetic pair
    assert s["per_part"]["reversed"]["length_rule_agrees_with_majority"]["p"] == 1.0


def test_read_labels_refuses_other_ids_bad_labels_and_blanks_unless_allowed(tmp_path):
    path = tmp_path / "sheet_ivan.csv"
    path.write_text("id,label\nx1,A\n", encoding="utf-8")
    with pytest.raises(ValueError, match="differ"):
        audit.read_labels(path, ["x1", "x2"])
    path.write_text("id,label\nx1,A\nx2,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no label"):
        audit.read_labels(path, ["x1", "x2"])
    assert audit.read_labels(path, ["x1", "x2"], allow_blank=True) == {"x1": "A", "x2": None}
    path.write_text("id,label\nx1,A\nx2,tie\n", encoding="utf-8")
    with pytest.raises(ValueError, match="A or B"):
        audit.read_labels(path, ["x1", "x2"], allow_blank=True)


def test_read_labels_refuses_a_repeated_id(tmp_path):
    path = tmp_path / "sheet_ivan.csv"
    path.write_text("id,label\nx1,A\nx1,B\nx2,A\n", encoding="utf-8")
    with pytest.raises(ValueError, match="more than once"):
        audit.read_labels(path, ["x1", "x2"])
