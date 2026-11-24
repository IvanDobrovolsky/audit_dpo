import csv
import io
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import active_ppi
import census_verdicts
import config
import draw_audit
from audit_dpo import pipeline, sampling
from audit_dpo.hashspec import file_sha256

SALT = "0" * 32
ORDERS = ("o1", "o2")
H50_PLAN = ["rev"] * 120 + ["conf"] * 100 + ["pos"] * 40 + ["split"] * 30 + ["mute"] * 10
CLASS_WORDS = ("Reversed", "Confirmed", "Contested", "Missing", "uf:", "p0")


def verdict(kind, judge, order):
    """Return a judge's verdict code (C, R or X) on a pair of the given kind."""
    if kind == "pos":  # follows slot A, whatever is in it
        return "C" if order == "o1" else "R"
    if kind == "split":
        return "R" if judge == "claude" else "C"
    if kind == "mute" and judge == "llama33":
        return "X"
    return "R" if kind == "rev" else "C"


def letter(code, order):
    """Return the slot letter that holds the response a verdict code prefers."""
    chosen = "A" if order == "o1" else "B"
    return chosen if code == "C" else "AB".replace(chosen, "")


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def census_rows(plan):
    """Return the items, requests, raw records and texts of a census whose judges answer by each pair's kind."""
    items, requests, raw, texts = [], [], [], {}
    for i, (part, kind) in enumerate(plan):
        key = f"uf:p{i:04d}"
        chosen, rejected = f"chosen answer {i} " + "c" * (i % 5), f"rejected answer {i} " + "r" * (i % 3)
        texts[key] = (f"question {i}", chosen, rejected)
        items.append(
            {
                **{"item_key": key, "prompt_id": key[3:], "part": part, "rank": i, "tie": int(i % 4 == 0)},
                **{"lc": len(chosen), "lr": len(rejected), "source": "flan", "task": 1, "fg_chosen": 4.0},
                "fg_rejected": "",
            }
        )
        for j in config.JUDGES:
            for o in ORDERS:
                rk = f"{key}|{j}|{o}"
                requests.append({"request_key": rk, "item_key": key, "judge": j, "order": o, "prompt": "main"})
                v = verdict(kind, j, o)
                text = "I cannot tell." if v == "X" else letter(v, o)
                code, got = ("INVALID", None) if v == "X" else ("VALID", text)
                raw.append({"request_key": rk, "attempt": 1, "final": True, "code": code, "verdict": got, "text": text})
    return items, requests, raw, texts


def make_census(runs, h50_plan=H50_PLAN, n_open=0, open_code="API_ERROR"):
    """Write a census folder under ``runs``; the first ``n_open`` requests end in ``open_code``. Return the texts."""
    run_dir = runs / config.CENSUS_RUN
    run_dir.mkdir(parents=True)
    plan = [("E20", "conf")] * 10 + [("H50", k) for k in h50_plan]
    items, requests, raw, texts = census_rows(plan)
    for r in raw[:n_open]:
        r.update(code=open_code, verdict=None, text=None)
    pd.DataFrame(items).to_csv(run_dir / "items.csv", index=False)
    write_jsonl(run_dir / "requests.jsonl", requests)
    write_jsonl(run_dir / "raw.jsonl", raw)
    manifest = {
        "run_id": config.CENSUS_RUN,
        "kind": "census",
        "requests_sha256": file_sha256(run_dir / "requests.jsonl"),
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    return texts


def frame_of(texts):
    """Return a frame with the columns ``load_texts`` reads."""
    keys = list(texts)
    ins, ch, rj = zip(*texts.values(), strict=True)
    return pd.DataFrame(
        {"prompt_id": [k[3:] for k in keys], "instruction": ins, "chosen_text": ch, "rejected_text": rj}
    ).assign(lc=lambda d: d.chosen_text.str.len(), lr=lambda d: d.rejected_text.str.len())


@pytest.fixture
def runs(tmp_path, monkeypatch):
    """Point config.RUNS at a temporary folder and serve the pinned texts from a synthetic frame."""
    monkeypatch.setattr(config, "RUNS", tmp_path / "runs")
    texts = {}
    monkeypatch.setattr(pipeline, "load_frame", lambda: (SimpleNamespace(frame=frame_of(texts)), {}))
    return config.RUNS, texts


def pairs_of(runs, h50_plan=H50_PLAN):
    make_census(runs, h50_plan)
    return census_verdicts.load_pairs(runs / config.CENSUS_RUN)


def test_draw_is_deterministic_for_a_seed_and_salt(tmp_path):
    pairs = pairs_of(tmp_path, H50_PLAN)
    key = draw_audit.draw_key(pairs, SALT)
    assert key.equals(draw_audit.draw_key(pairs, SALT))
    assert key.id.is_unique and key.item_key.is_unique and list(key.id) == sorted(key.id)
    assert list(key.columns) == ["id", "item_key", "part", "pi", "f", "tie", *(f"order_{a}" for a in config.AUTHORS)]
    other = draw_audit.draw_key(pairs, "1" * 32)
    # the parts depend only on the public seed; ids and answer orders depend on the secret salt
    assert sorted(other.item_key) == sorted(key.item_key) and set(other.id).isdisjoint(key.id)
    assert {"x" + sampling.h(config.PURPOSES["sheet_id"], k)[:12] for k in key.item_key}.isdisjoint(key.id)
    assert (key.order_ivan != key.order_wen).any() and set(key.order_ivan) == set(ORDERS)


def expected_inclusion(pairs, in_f, n_f):
    """Return pi = 1 - (1 - pi_F)(1 - pi_A) for every H50 pair, with Part A drawn outside Part F to fill the audit."""
    h50 = pairs[pairs.part == "H50"]
    cls = h50.set_index("item_key").cls
    lam = pd.Series(active_ppi.poisson_sizes(h50.f.to_numpy(), config.ACTIVE_FLOOR), index=h50.item_key)
    n_a = config.N_FLIP_CHECK + config.N_ACTIVE - n_f
    pi_a = (n_a * lam / lam[~lam.index.isin(in_f)].sum()).clip(upper=1)
    pi_f = (cls == "Reversed") * n_f / max((cls == "Reversed").sum(), 1)
    return 1 - (1 - pi_f) * (1 - pi_a)


def test_parts_and_inclusion_probabilities(tmp_path):
    pairs = pairs_of(tmp_path, H50_PLAN)
    key = draw_audit.draw_key(pairs, SALT).set_index("item_key")
    cls = pairs.set_index("item_key").cls
    in_f, in_a = key.part == "F", key.part == "A"
    assert in_f.sum() == config.N_FLIP_CHECK and in_a.sum() == config.N_ACTIVE and set(key.part) == {"F", "A"}
    assert (cls[key.index[in_f]] == "Reversed").all() and (pairs.set_index("item_key").part[key.index] == "H50").all()
    expected_f = sampling.draw(cls.index[(cls == "Reversed")].tolist(), config.PURPOSES["flip_check"], 50).primary
    assert sorted(key.index[in_f]) == sorted(expected_f)
    # Part A favours pairs the judges split on: f strictly between 0 and 1
    assert key.f[in_a].between(0, 1, inclusive="neither").mean() > 0.25
    pi = expected_inclusion(pairs, set(key.index[in_f]), config.N_FLIP_CHECK)
    assert key.pi.to_numpy() == pytest.approx(pi[key.index].to_numpy())
    # Part A is the first pairs outside Part F in the u / lambda ranking over H50
    h50 = pairs[pairs.part == "H50"].reset_index(drop=True)
    u = active_ppi.hash_uniforms(h50.item_key.tolist(), config.PURPOSES["active"])
    lam = active_ppi.poisson_sizes(h50.f.to_numpy(), config.ACTIVE_FLOOR)
    ranked = [k for k in h50.item_key.to_numpy()[np.argsort(u / lam)] if k not in set(key.index[in_f])]
    assert sorted(key.index[in_a]) == sorted(ranked[: config.N_ACTIVE])


@pytest.mark.parametrize("n_reversed", [0, 20, 49, 50, 120])
def test_the_audit_always_has_the_same_number_of_distinct_pairs(tmp_path, n_reversed):
    plan = ["rev"] * n_reversed + ["conf"] * (220 - n_reversed) + ["pos"] * 30 + ["split"] * 30
    pairs = pairs_of(tmp_path, plan)
    key = draw_audit.draw_key(pairs, SALT)
    n_f = min(n_reversed, config.N_FLIP_CHECK)
    assert len(key) == key.item_key.nunique() == config.N_FLIP_CHECK + config.N_ACTIVE
    assert (key.part == "F").sum() == n_f and (key.part == "A").sum() == config.N_FLIP_CHECK + config.N_ACTIVE - n_f
    reversed_keys = set(pairs.item_key[(pairs.part == "H50") & (pairs.cls == "Reversed")])
    if n_reversed <= config.N_FLIP_CHECK:
        assert set(key.item_key[key.part == "F"]) == reversed_keys and (key.pi[key.part == "F"] == 1).all()
    pi = expected_inclusion(pairs, set(key.item_key[key.part == "F"]), n_f)
    assert key.pi.to_numpy() == pytest.approx(pi[key.item_key].to_numpy())


def test_draw_refuses_when_h50_cannot_fill_the_audit(tmp_path):
    pairs = pairs_of(tmp_path, ["rev"] * 30 + ["conf"] * 60)
    with pytest.raises(ValueError, match="fewer pairs than the audit size"):
        draw_audit.draw_key(pairs, SALT)


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_main_writes_blind_sheets_once(runs):
    runs_dir, texts = runs
    texts.update(make_census(runs_dir))
    draw_audit.main()
    audit = runs_dir / config.AUDIT_RUN
    key = pd.read_csv(audit / "key" / "key.csv", dtype={"id": str})
    m = json.loads((audit / "manifest.json").read_text())
    assert m["census_run_id"] == config.CENSUS_RUN and m["n_pairs"] == len(key) and m["kind"] == "audit"
    assert len(key) == config.N_FLIP_CHECK + config.N_ACTIVE
    assert "experiment_01_judge_panel/openrouter.py" in m["code_sha256"]  # the verdict rule decides f
    assert len((audit / "key" / "salt.txt").read_text().strip()) == 32
    instructions = (audit / "INSTRUCTIONS.txt").read_text()
    assert draw_audit.prompt_question() in instructions and "[response A]" in instructions and "labels/" in instructions
    sheets = {a: (audit / "sheets" / f"{a}.csv").read_text() for a in config.AUTHORS}
    for text in [*sheets.values(), instructions, json.dumps(m)]:
        assert not any(word in text for word in CLASS_WORDS)
    rows = {a: read_csv(audit / "sheets" / f"{a}.csv") for a in config.AUTHORS}
    assert all(list(csv.reader(io.StringIO(t)))[0] == draw_audit.SHEET_COLUMNS for t in sheets.values())
    assert all([r["id"] for r in rs] == list(key.id) for rs in rows.values())
    assert all(r["question"] == draw_audit.prompt_question() and r["label"] == "" for rs in rows.values() for r in rs)
    for a, rs in rows.items():
        for r, item_key, order in zip(rs, key.item_key, key[f"order_{a}"], strict=True):
            instruction, chosen, rejected = texts[item_key]
            assert (r["instruction"], r["response_A"], r["response_B"]) == (
                (instruction, chosen, rejected) if order == "o1" else (instruction, rejected, chosen)
            )
    with pytest.raises(SystemExit, match="exists"):
        draw_audit.main()


def test_main_refuses_an_incomplete_census_and_a_text_mismatch(runs, capsys):
    runs_dir, texts = runs
    texts.update(make_census(runs_dir, n_open=1))
    with pytest.raises(SystemExit, match="not complete") as e:
        draw_audit.main()
    assert not any(word in str(e.value) for word in CLASS_WORDS)
    assert not (runs_dir / config.AUDIT_RUN).exists() and capsys.readouterr().out == ""
    census = runs_dir / config.CENSUS_RUN
    (first,) = [json.loads(line) for line in (census / "requests.jsonl").open()][:1]
    resent = {"request_key": first["request_key"], "attempt": 2, "final": True, "code": "VALID", "verdict": "A"}
    with open(census / "raw.jsonl", "a") as f:
        f.write(json.dumps({**resent, "text": "A"}) + "\n")
    draw_audit.check_census_complete(census)  # the last final record of a resent request counts
    with pytest.raises(ValueError, match="not a built census"):
        draw_audit.check_census_complete(runs_dir)
    pairs = census_verdicts.load_pairs(census)
    keys = pairs.item_key[pairs.part == "H50"].tolist()[:3]
    texts[keys[0]] = ("question", "a longer chosen answer than the census had", "x")
    with pytest.raises(ValueError, match="do not match"):
        draw_audit.load_texts(pairs, keys)


@pytest.mark.parametrize(
    "code,complete", [("REJECTED", True), ("INVALID", True), ("HALT", False), ("API_ERROR", False)]
)
def test_completeness_follows_the_final_codes(tmp_path, code, complete):
    make_census(tmp_path, n_open=3, open_code=code)
    census = tmp_path / config.CENSUS_RUN
    if complete:
        draw_audit.check_census_complete(census)
    else:
        with pytest.raises(ValueError, match="not complete"):
            draw_audit.check_census_complete(census)


def test_write_audit_leaves_nothing_behind_on_failure(runs, monkeypatch):
    runs_dir, texts = runs
    texts.update(make_census(runs_dir))
    pairs = census_verdicts.load_pairs(runs_dir / config.CENSUS_RUN)
    key = draw_audit.draw_key(pairs, SALT)
    monkeypatch.setattr(draw_audit, "audit_manifest", lambda *a: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        draw_audit.write_audit(runs_dir / config.CENSUS_RUN, runs_dir / config.AUDIT_RUN, key, texts, SALT)
    assert sorted(p.name for p in runs_dir.iterdir()) == [config.CENSUS_RUN]
