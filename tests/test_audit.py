"""Tests of audit.py: the two parts, their inclusion probabilities, the label files, the audit draw and the one-draw rule."""

import numpy as np
import pandas as pd
import pytest
from test_panel import fake_judges, make_pairs

import audit_dpo.config
from audit_dpo import sampling
from experiment_01_judge_panel import active_ppi, audit, config, panel, reproduce

H50, E20 = audit_dpo.config.H50, audit_dpo.config.E20
F_OF = {"rev": 1.0, "conf": 0.0, "pos": 0.5, "split": 1 / 3}
CLASS_OF = {"rev": "Reversed", "conf": "Confirmed", "pos": "Contested", "split": "Contested"}
KEY_COLUMNS = ["id", "item_key", "part", "pi", "f", "tie", "order"]
SHEET_COLUMNS = ["id", "instruction", "response_A", "response_B", "label"]
CLASS_WORDS = ("Reversed", "Confirmed", "Contested", "Missing")


def pair_table(n_reversed=120):
    """Return a pair table: 300 H50 pairs, n_reversed of them Reversed, and 10 E20 Reversed pairs never drawn."""
    plan = ["rev"] * n_reversed + ["conf"] * (220 - n_reversed) + ["pos"] * 40 + ["split"] * 40
    h50 = pd.DataFrame({"item_key": [f"h{i:04d}" for i in range(len(plan))], "slice": H50})
    h50 = h50.assign(f=[F_OF[k] for k in plan], cls=[CLASS_OF[k] for k in plan], tie=[i % 4 == 0 for i in h50.index])
    e20 = pd.DataFrame({"item_key": [f"e{i:04d}" for i in range(10)], "slice": E20, "f": 1.0, "cls": "Reversed"})
    return pd.concat([e20.assign(tie=False), h50], ignore_index=True)


def side_with_the_panel(author, kind, chosen, rejected):
    """Return rater1's and rater2's letter, UF-rejected's slot exactly on the reversed kinds; rater3 always answers A."""
    return "A" if author == "rater3" else rejected if "rev" in kind else chosen


def fill(label=side_with_the_panel):
    """Fill every author's label file in place with ``label(author, kind, chosen slot, rejected slot)``."""
    for author in config.AUTHORS:
        path = config.LABELS / f"{author}.csv"
        rows = pd.read_csv(path, dtype=str, keep_default_na=False)
        kinds = rows.instruction.str.extract(r"\[(\w+)\]")[0]
        chosen = np.where(rows.response_A.str.startswith("chosen answer"), "A", "B")
        rejected = np.where(chosen == "A", "B", "A")
        rows["label"] = [label(author, *x) for x in zip(kinds, chosen, rejected, strict=True)]
        rows.to_csv(path, index=False, lineterminator="\n")


def test_parts_follow_the_seed_and_ids_and_orders_are_random():
    key, other = audit.draw_audit(pair_table()), audit.draw_audit(pair_table())
    assert list(key.columns) == KEY_COLUMNS and list(key.id) == sorted(key.id) and key.id.is_unique
    assert key.id.str.fullmatch(r"x\d{6}").all() and key.item_key.str.startswith("h").all()
    a, b = (k.sort_values("item_key").reset_index(drop=True) for k in (key, other))
    assert a[KEY_COLUMNS[1:-1]].equals(b[KEY_COLUMNS[1:-1]])
    assert (a.id != b.id).any() and (a.order != b.order).any() and set(key.order) == set(config.ORDERS)


def test_part_f_and_part_a_and_their_inclusion_probabilities():
    pairs = pair_table()
    key = audit.draw_audit(pairs).set_index("item_key")
    h50 = pairs[pairs.slice == H50].reset_index(drop=True)
    in_f = sorted(key.index[key.part == "F"])
    assert in_f == sorted(sampling.draw(h50.item_key[h50.cls == "Reversed"], "audit-flip-check", 50))
    sizes = active_ppi.poisson_sizes(h50.f.to_numpy(), config.ACTIVE_FLOOR)
    u = np.array([sampling.hash_int("audit-active", k) / 2**256 for k in h50.item_key])
    ranked = [k for k in h50.item_key.to_numpy()[np.argsort(u / sizes)] if k not in in_f]
    assert sorted(key.index[key.part == "A"]) == sorted(ranked[:50])
    lam = pd.Series(sizes, index=h50.item_key)
    pi_a = (50 * lam / lam.drop(in_f).sum()).clip(upper=1)
    pi_f = (h50.set_index("item_key").cls == "Reversed") * 50 / 120
    assert key.pi.to_numpy() == pytest.approx((1 - (1 - pi_f) * (1 - pi_a))[key.index].to_numpy())


@pytest.mark.parametrize("n_reversed", [0, 20, 49, 50, 120])
def test_the_audit_always_has_100_distinct_pairs(n_reversed):
    key = audit.draw_audit(pair_table(n_reversed))
    n_f = min(n_reversed, config.N_FLIP_CHECK)
    assert len(key) == key.item_key.nunique() == config.N_AUDIT and (key.part == "F").sum() == n_f
    assert (key.pi[key.part == "F"] == 1).all() == (n_reversed <= config.N_FLIP_CHECK)


def test_main_writes_three_identical_label_files_and_the_key_and_draws_once(exp1, monkeypatch, logs):
    monkeypatch.setattr(config, "N_FLIP_CHECK", 4)
    monkeypatch.setattr(config, "N_AUDIT", 10)
    exp1.append(make_pairs())
    fake_judges(monkeypatch)
    panel.main()
    logs()
    audit.main()
    files = {a: (config.LABELS / f"{a}.csv").read_bytes() for a in config.AUTHORS}
    assert len(set(files.values())) == 1
    out, sheet = "\n".join(logs()), files["rater1"].decode()
    assert "10 pairs drawn from the complete panel run" in out
    assert not any(word in text for text in (out, sheet) for word in CLASS_WORDS)
    key = pd.read_csv(config.LABELS / "audit_draw.csv", dtype={"id": str})
    rows = pd.read_csv(config.LABELS / "rater1.csv", dtype=str, keep_default_na=False)
    assert list(key.columns) == KEY_COLUMNS and list(rows.columns) == SHEET_COLUMNS
    assert list(rows.id) == list(key.id) and set(rows.label) == {""} and (key.part == "F").sum() == 4
    texts = panel.texts_of(panel.panel_pairs())
    for row, item_key, order in zip(rows.itertuples(), key.item_key, key.order, strict=True):
        instruction, chosen, rejected = texts[item_key]
        expected = (chosen, rejected) if order == config.CHOSEN_FIRST else (rejected, chosen)
        assert (row.instruction, row.response_A, row.response_B) == (instruction, *expected)
    with pytest.raises(SystemExit, match="already have rows"):
        audit.main()  # even before anyone has labelled
    assert {a: (config.LABELS / f"{a}.csv").read_bytes() for a in config.AUTHORS} == files


def test_the_audit_waits_for_a_complete_panel_run(exp1):
    exp1.append(make_pairs())
    with pytest.raises(SystemExit, match="panel run is not complete"):
        audit.main()
    assert score_labels_are_empty()


def score_labels_are_empty():
    return all(len(open(config.LABELS / f"{a}.csv").read().splitlines()) == 1 for a in config.AUTHORS)


def test_reproduce_reads_a_label_file_byte_exact(tmp_path):
    path = tmp_path / "sheet.csv"
    pd.DataFrame({"id": ["x1"], "text": ["a\r\nb\rc\n"]}).to_csv(path, index=False, lineterminator="\n")
    assert reproduce.read_text_csv(path).text[0] == "a\r\nb\rc\n"
