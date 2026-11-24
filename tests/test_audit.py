"""Tests of audit.py on a synthetic panel run: the two parts, their inclusion probabilities, the sheets and the gate."""

import csv
import io
import json

import numpy as np
import pandas as pd
import pytest
from test_panel import letter

import audit_dpo.config
from audit_dpo import sampling, ultrafeedback
from experiment_01_judge_panel import active_ppi, audit, config, panel

O1, O2 = config.ORDERS
H50_PLAN = ["rev"] * 120 + ["conf"] * 100 + ["pos"] * 40 + ["split"] * 30 + ["mute"] * 10
CLASS_WORDS = ("Reversed", "Confirmed", "Contested", "Missing", "uf:", "p0")
KEY_COLUMNS = ["id", "item_key", "part", "pi", "f", "tie", "order"]
IDS = ["x1", "x2", "x3"]


def verdict(kind, judge, order):
    """Return a judge's verdict code (C, R or X) on a pair of the given kind."""
    if kind == "pos":  # follows slot A, whatever is in it
        return "C" if order == O1 else "R"
    if kind == "split":
        return "R" if judge == "claude" else "C"
    if kind == "mute" and judge == "llama":
        return "X"
    return "R" if kind == "rev" else "C"


def make_panel(folder, h50_plan=H50_PLAN, n_open=0, open_code="API_ERROR"):
    """Write a panel run whose judges answer by each pair's kind; the first ``n_open`` Claude jobs end in ``open_code``.

    Return the ranked pairs: 10 E20 pairs, then one H50 pair per kind of ``h50_plan``.
    """
    plan = [(audit_dpo.config.E20, "conf")] * 10 + [(audit_dpo.config.H50, k) for k in h50_plan]
    rows, lines = [], {j: [] for j in config.JUDGES}
    for i, (part, kind) in enumerate(plan):
        chosen, rejected = f"chosen answer {i} " + "c" * (i % 5), f"rejected answer {i} " + "r" * (i % 3)
        texts = {"instruction": f"question {i}", "chosen_text": chosen, "rejected_text": rejected}
        rows.append({"prompt_id": f"p{i:04d}", "slice": part, "rank": i, "tie": i % 4 == 0, **texts})
        for judge in config.JUDGES:
            for order in config.ORDERS:
                code = verdict(kind, judge, order)
                text = "I cannot tell." if code == "X" else letter(code, order)
                answer = "INVALID" if code == "X" else "VALID"
                lines[judge].append({"item_key": f"uf:p{i:04d}", "order": order, "code": answer, "text": text})
    for line in lines["claude"][:n_open]:
        line.update(code=open_code, text=None)
    folder.mkdir(parents=True)
    for judge, judge_lines in lines.items():
        text = "".join(json.dumps({**x, "attempt": 1, "cost_usd": 0}) + "\n" for x in judge_lines)
        (folder / f"{judge}.jsonl").write_text(text, encoding="utf-8")
    pairs = pd.DataFrame(rows)
    return pairs.assign(lc=pairs.chosen_text.str.len(), lr=pairs.rejected_text.str.len())


def kind_of(item_key):
    return H50_PLAN[int(item_key[4:]) - 10]  # make_panel puts 10 E20 pairs first


def side_with_the_panel(author, item_key, order):
    """Ivan and Keshav prefer UF-rejected exactly on the pairs all judges reverse; Wen always answers A."""
    return "A" if author == "wen" else letter("R" if kind_of(item_key) == "rev" else "C", order)


def fill(audit_dir, pick=side_with_the_panel):
    """Write each author's filled sheet to ``labels/``, with ``pick(author, item_key, order)`` as the label."""
    key = audit.read_audit_key(audit_dir).set_index("id")
    (audit_dir / "labels").mkdir(exist_ok=True)
    for a in config.AUTHORS:
        with open(audit_dir / "sheets" / f"{a}.csv", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            r["label"] = pick(a, key.item_key[r["id"]], key.order[r["id"]])
        with open(audit_dir / "labels" / f"{a}.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=audit.SHEET_COLUMNS)
            w.writeheader()
            w.writerows(rows)


@pytest.fixture
def runs(tmp_path, monkeypatch):
    """Point the run folders at tmp_path and serve the ranked pairs that ``make_panel`` returns into the list."""
    monkeypatch.setattr(config, "PANEL_DIR", tmp_path / "panel")
    monkeypatch.setattr(config, "AUDIT_DIR", tmp_path / "audit")
    served = []
    monkeypatch.setattr(ultrafeedback, "load_ranked_pairs", lambda: (served[-1], {}))
    return served


def pairs_of(folder, h50_plan=H50_PLAN):
    ranked = make_panel(folder, h50_plan)
    return panel.load_pairs(folder, panel.panel_pairs(ranked))


def test_parts_follow_the_seed_and_ids_and_orders_are_random(tmp_path):
    pairs = pairs_of(tmp_path / "panel")
    key = audit.draw_key(pairs)
    assert key.id.is_unique and key.item_key.is_unique and list(key.id) == sorted(key.id)
    assert key.id.str.fullmatch("x[0-9a-f]{12}").all() and list(key.columns) == KEY_COLUMNS
    other = audit.draw_key(pairs)
    a, b = (k.sort_values("item_key").reset_index(drop=True) for k in (key, other))
    fixed = ["item_key", "part", "pi", "f", "tie"]
    assert a[fixed].equals(b[fixed]) and set(other.id).isdisjoint(key.id)
    assert set(key.order) == set(config.ORDERS) and (a.order != b.order).any()


def test_sheet_ids_are_distinct_even_when_a_draw_repeats(monkeypatch):
    tokens = iter(["aa" * 6, "aa" * 6, "bb" * 6])
    monkeypatch.setattr(audit.secrets, "token_hex", lambda n: next(tokens))
    assert audit.sheet_ids(2) == ["x" + "aa" * 6, "x" + "bb" * 6]


def expected_inclusion(pairs, in_f, n_f):
    """Return pi = 1 - (1 - pi_F)(1 - pi_A) for every H50 pair, with Part A drawn outside Part F to fill the audit."""
    h50 = pairs[pairs.part == audit_dpo.config.H50]
    cls = h50.set_index("item_key").cls
    lam = pd.Series(active_ppi.poisson_sizes(h50.f.to_numpy(), config.ACTIVE_FLOOR), index=h50.item_key)
    n_a = config.N_FLIP_CHECK + config.N_ACTIVE - n_f
    pi_a = (n_a * lam / lam[~lam.index.isin(in_f)].sum()).clip(upper=1)
    pi_f = (cls == "Reversed") * n_f / max((cls == "Reversed").sum(), 1)
    return 1 - (1 - pi_f) * (1 - pi_a)


def test_parts_and_inclusion_probabilities(tmp_path):
    pairs = pairs_of(tmp_path / "panel")
    key = audit.draw_key(pairs).set_index("item_key")
    cls = pairs.set_index("item_key").cls
    in_f, in_a = key.part == "F", key.part == "A"
    assert in_f.sum() == config.N_FLIP_CHECK and in_a.sum() == config.N_ACTIVE and set(key.part) == {"F", "A"}
    assert (cls[key.index[in_f]] == "Reversed").all()
    assert (pairs.set_index("item_key").part[key.index] == audit_dpo.config.H50).all()
    expected_f = sampling.draw(cls.index[(cls == "Reversed")].tolist(), config.PURPOSES["flip_check"], 50)
    assert sorted(key.index[in_f]) == sorted(expected_f)
    # Part A favours pairs the judges split on: f strictly between 0 and 1
    assert key.f[in_a].between(0, 1, inclusive="neither").mean() > 0.25
    # Part A is the first pairs outside Part F in the u / lambda ranking over H50
    h50 = pairs[pairs.part == audit_dpo.config.H50].reset_index(drop=True)
    u = active_ppi.hash_uniforms(h50.item_key.tolist(), config.PURPOSES["active"])
    lam = active_ppi.poisson_sizes(h50.f.to_numpy(), config.ACTIVE_FLOOR)
    ranked = [k for k in h50.item_key.to_numpy()[np.argsort(u / lam)] if k not in set(key.index[in_f])]
    assert sorted(key.index[in_a]) == sorted(ranked[: config.N_ACTIVE])


@pytest.mark.parametrize("n_reversed", [0, 20, 49, 50, 120])
def test_the_audit_always_has_the_same_number_of_distinct_pairs(tmp_path, n_reversed):
    plan = ["rev"] * n_reversed + ["conf"] * (220 - n_reversed) + ["pos"] * 30 + ["split"] * 30
    pairs = pairs_of(tmp_path / "panel", plan)
    key = audit.draw_key(pairs)
    n_f = min(n_reversed, config.N_FLIP_CHECK)
    assert len(key) == key.item_key.nunique() == config.N_FLIP_CHECK + config.N_ACTIVE
    assert (key.part == "F").sum() == n_f and (key.part == "A").sum() == config.N_FLIP_CHECK + config.N_ACTIVE - n_f
    reversed_keys = set(pairs.item_key[(pairs.part == audit_dpo.config.H50) & (pairs.cls == "Reversed")])
    if n_reversed <= config.N_FLIP_CHECK:
        assert set(key.item_key[key.part == "F"]) == reversed_keys and (key.pi[key.part == "F"] == 1).all()
    pi = expected_inclusion(pairs, set(key.item_key[key.part == "F"]), n_f)
    assert key.pi.to_numpy() == pytest.approx(pi[key.item_key].to_numpy())


def test_draw_refuses_when_h50_cannot_fill_the_audit(tmp_path):
    pairs = pairs_of(tmp_path / "panel", ["rev"] * 30 + ["conf"] * 60)
    with pytest.raises(ValueError, match="fewer pairs than the audit size"):
        audit.draw_key(pairs)


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_main_writes_three_identical_blind_sheets_and_the_key_once(runs, capsys):
    ranked = make_panel(config.PANEL_DIR)
    runs.append(ranked)
    audit.main()
    folder = config.AUDIT_DIR
    assert sorted(p.name for p in folder.iterdir()) == ["key", "sheets"]
    assert sorted(p.name for p in (folder / "key").iterdir()) == ["key.csv"]
    assert sorted(p.name for p in (folder / "sheets").iterdir()) == sorted(f"{a}.csv" for a in config.AUTHORS)
    key = audit.read_audit_key(folder)
    assert list(key.columns) == KEY_COLUMNS and len(key) == config.N_FLIP_CHECK + config.N_ACTIVE
    sheets = {a: (folder / "sheets" / f"{a}.csv").read_bytes() for a in config.AUTHORS}
    assert len(set(sheets.values())) == 1
    sheet = next(iter(sheets.values())).decode()
    for text in [sheet, capsys.readouterr().out]:
        assert not any(word in text for word in CLASS_WORDS)
    assert list(csv.reader(io.StringIO(sheet)))[0] == audit.SHEET_COLUMNS
    rows = read_csv(folder / "sheets" / "ivan.csv")
    assert [r["id"] for r in rows] == list(key.id) and all(r["label"] == "" for r in rows)
    texts = panel.texts_of(ranked)
    for r, item_key, order in zip(rows, key.item_key, key.order, strict=True):
        instruction, chosen, rejected = texts[item_key]
        expected = (instruction, chosen, rejected) if order == O1 else (instruction, rejected, chosen)
        assert (r["instruction"], r["response_A"], r["response_B"]) == expected
    with pytest.raises(SystemExit, match="exists"):
        audit.main()


@pytest.mark.parametrize(
    "code,complete", [("REJECTED", True), ("INVALID", True), ("HALT", False), ("API_ERROR", False)]
)
def test_the_audit_is_drawn_only_from_a_complete_panel_run(runs, capsys, code, complete):
    runs.append(make_panel(config.PANEL_DIR, n_open=3, open_code=code))
    if complete:
        audit.main()
        assert config.AUDIT_DIR.exists()
        return
    with pytest.raises(SystemExit, match="not complete") as e:
        audit.main()
    assert not any(word in str(e.value) for word in CLASS_WORDS)
    assert not config.AUDIT_DIR.exists() and capsys.readouterr().out == ""
    with open(config.PANEL_DIR / "claude.jsonl", "a") as f:  # a rerun's last line closes each open job
        for line in list(panel.read_lines(config.PANEL_DIR / "claude.jsonl"))[:3]:
            f.write(json.dumps({**line, "attempt": 2, "code": "VALID", "text": "A"}) + "\n")
    audit.main()
    assert config.AUDIT_DIR.exists()


def test_write_audit_leaves_nothing_behind_on_failure(tmp_path, monkeypatch):
    ranked = make_panel(tmp_path / "panel")
    key = audit.draw_key(panel.load_pairs(tmp_path / "panel", panel.panel_pairs(ranked)))
    write = audit.write_text
    monkeypatch.setattr(audit, "write_text", lambda path, text: 1 / 0 if path.name == "key.csv" else write(path, text))
    with pytest.raises(ZeroDivisionError):
        audit.write_audit(tmp_path / "audit", key, panel.texts_of(ranked))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["panel"]


def write_labelled_audit(audit_dir, labels=None):
    """Write a minimal drawn audit (the key) and each author's label file (default all A)."""
    (audit_dir / "key").mkdir(parents=True)
    key = pd.DataFrame({"id": IDS, "item_key": [f"uf:p{i}" for i in range(len(IDS))], "part": "F"})
    key.to_csv(audit_dir / "key" / "key.csv", index=False)
    write_label_files(audit_dir, labels or {})


def write_label_files(audit_dir, labels):
    """Write labels/<author>.csv for every author; ``labels`` maps an author to its CSV text (default all A)."""
    (audit_dir / "labels").mkdir(exist_ok=True)
    for a in config.AUTHORS:
        text = labels.get(a, "id,label\n" + "".join(f"{i},A\n" for i in IDS))
        (audit_dir / "labels" / f"{a}.csv").write_bytes(text.encode())


def test_a_whole_audit_passes_and_returns_its_labels(tmp_path):
    write_labelled_audit(tmp_path / "audit", {"wen": "﻿id,label\r\nx3,B\r\nx1,A\r\nx2,B\r\n"})
    key, labels = audit.read_labelled_audit(tmp_path / "audit")
    assert list(key.id) == IDS and set(labels) == set(config.AUTHORS)
    assert labels["wen"] == {"x1": "A", "x2": "B", "x3": "B"}


def test_refuses_an_audit_not_drawn_yet(tmp_path):
    with pytest.raises(ValueError, match="not back yet.*draw the audit first"):
        audit.read_labelled_audit(tmp_path / "audit")


@pytest.mark.parametrize(
    "text,match",
    [
        (None, "not back yet"),
        ("id,label\nx1,A\nx2,B\n", "missing, extra or repeated"),
        ("id,label\nx1,A\nx2,B\nx3,A\nx3,A\n", "missing, extra or repeated"),
        ("id,label\nx1,A\nx2,B\nx3,\n", "1 rows need a label of exactly A or B"),
        ("id,label\nx1,a\nx2,B\nx3,A\n", "exactly A or B"),
        ("id,label\nx1, A\nx2,B\nx3,A\n", "exactly A or B"),
        ("id,label\nx1,tie\nx2,B\nx3,A\n", "exactly A or B"),
        ("id\nx1\nx2\nx3\n", "3 rows need a label"),
    ],
)
def test_refuses_until_every_author_has_labelled_every_id_with_a_or_b(tmp_path, text, match):
    folder = tmp_path / "audit"
    write_labelled_audit(folder)
    if text is None:
        (folder / "labels" / "keshav.csv").unlink()
    else:
        write_label_files(folder, {"keshav": text})
    with pytest.raises(ValueError, match=match):
        audit.read_labelled_audit(folder)
