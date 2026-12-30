"""Tests for the agreement statistics between our per-pair DPO losses and Selective DPO's scores (synthetic data)."""

import io
import json

import numpy as np
import pandas as pd
import pytest

import audit_dpo.config
import audit_dpo.train.config
from audit_dpo.analysis import agreement, config


def _ids(n: int) -> np.ndarray:
    return agreement.tie_break(pd.Index([f"p{i:03d}" for i in range(n)]))


def test_identical_scores_agree_fully_and_reversed_scores_disagree_fully():
    score, ids = np.arange(10.0), _ids(10)
    assert agreement.agreement(score, score, ids) == pytest.approx(
        {"spearman": 1.0, "overlap": 1.0, "jaccard": 1.0, "kappa": 1.0}
    )
    reverse = agreement.agreement(score, -score, ids)
    assert reverse["spearman"] == pytest.approx(-1.0)
    assert (reverse["overlap"], reverse["jaccard"], reverse["kappa"]) == (0.0, 0.0, -1.0)


def test_most_difficult_half_takes_the_top_n_over_2_and_breaks_ties_by_prompt_id():
    difficult = agreement.most_difficult_half(np.zeros(5), _ids(5))
    assert difficult.tolist() == [False, False, False, True, True]
    assert agreement.most_difficult_half(np.array([5.0, 1.0, 4.0, 2.0]), _ids(4)).tolist() == [True, False, True, False]


def test_each_order_is_judged_by_its_own_most_difficult_half():
    ids = _ids(8)
    order_a = np.arange(8.0)
    order_b = np.array([0.0, 1.0, 2.0, 7.0, 6.0, 5.0, 3.0, 4.0])  # its most difficult half is p003, p004, p005, p007
    ours = order_b.copy()
    assert agreement.agreement(ours, order_b, ids)["overlap"] == 1.0
    assert agreement.agreement(ours, order_a, ids)["overlap"] == 0.75  # A's most difficult half is p004 to p007


def test_seed_scores_average_each_seeds_checkpoints():
    order = pd.DataFrame(
        {
            "prompt_id": ["a", "b"],
            "loss_step00_seed41": [1.0, 3.0],
            "loss_step01_seed41": [3.0, 5.0],
            "loss_step00_seed42": [2.0, 2.0],
            "learning_order": [2.0, 3.333],
        }
    )
    scores = agreement.seed_scores(order)
    assert list(scores.columns) == ["seed41", "seed42", "learning_order"]
    assert scores.loc["a"].tolist() == [2.0, 2.0, 2.0]
    assert scores.loc["b", "seed41"] == 4.0


def _scores(n: int, rng: np.random.Generator) -> pd.DataFrame:
    base = rng.normal(size=n)
    scores = pd.DataFrame({"seed41": base + rng.normal(0, 0.1, n), "seed42": base + rng.normal(0, 0.1, n)})
    scores["learning_order"] = scores.mean(axis=1)
    scores.index = [f"p{i:03d}" for i in range(n)]
    return scores


def test_compare_reports_learning_order_seed_range_and_an_interval_around_the_estimate(monkeypatch):
    monkeypatch.setattr(config, "BOOTSTRAP_REPLICATES", 50)
    rng = np.random.default_rng(0)
    scores = _scores(200, rng)
    losses = pd.DataFrame({"prompt_id": scores.index, "dpo_loss": scores["learning_order"] + rng.normal(0, 0.5, 200)})
    result = agreement.compare(losses, config.PRIMARY_ORDER, scores, "test", online=False)
    point = result["vs_learning_order"]["spearman"]
    low, high = result["vs_learning_order_95ci"]["spearman"]
    assert 0.5 < point < 1.0 and low <= point <= high
    seed_low, seed_high = result["vs_single_seeds_range"]["spearman"]
    assert seed_low <= seed_high
    assert "spearman_within_step_bins" not in result


def test_compare_stops_when_one_of_our_pairs_is_missing_from_selective_dpo():
    scores = _scores(20, np.random.default_rng(1))
    losses = pd.DataFrame({"prompt_id": [*scores.index[:19], "unknown"], "dpo_loss": np.arange(20.0)})
    with pytest.raises(SystemExit, match="only 19 of 20 pairs"):
        agreement.compare(losses, "gemma", scores, "test", online=False)


def test_own_agreement_compares_seeds_within_and_orders_across_models():
    rng = np.random.default_rng(2)
    orders = {"m1": _scores(100, rng), "m2": _scores(100, rng)}
    own = agreement.own_agreement(orders)
    assert set(own["within_model"]["m1"]) == {"seed41_vs_seed42"}
    assert own["within_model"]["m1"]["seed41_vs_seed42"]["spearman"] > 0.9
    assert set(own["across_models"]["m1_vs_m2"]) == {"learning_order", "seed41"}


def test_our_runs_reads_each_pulled_file_and_adds_step_bins_for_the_online_loss(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "BOOTSTRAP_REPLICATES", 20)
    monkeypatch.setattr(audit_dpo.config, "TRAINED_MODELS", ("m",))
    rng = np.random.default_rng(3)
    scores = _scores(300, rng)
    losses = pd.DataFrame({"prompt_id": scores.index, "dpo_loss": scores["learning_order"], "step": np.arange(300)})
    for relative in audit_dpo.train.config.PER_PAIR_LOSSES.values():
        (tmp_path / "m" / relative).parent.mkdir(parents=True)
        losses.to_parquet(tmp_path / "m" / relative, index=False)
    report = agreement.our_runs(tmp_path, {config.PRIMARY_ORDER: scores, "gemma": scores})
    assert set(report) == {"m heldout_2fold", "m online_full_dpo"}
    online = report["m online_full_dpo"][config.PRIMARY_ORDER]
    assert online["vs_learning_order"]["spearman"] == pytest.approx(1.0)
    assert online["spearman_within_step_bins"] == pytest.approx(1.0)
    assert "spearman_within_step_bins" not in report["m heldout_2fold"][config.PRIMARY_ORDER]
    assert "vs_learning_order_95ci" not in report["m heldout_2fold"]["gemma"]


def write_primary_losses(root, model, losses):
    """Write a model's per-pair losses where the rank bins read them, under root."""
    path = root / model / audit_dpo.train.config.PER_PAIR_LOSSES[config.PRIMARY_LOSSES]
    path.parent.mkdir(parents=True)
    losses.to_parquet(path, index=False)


def test_the_rank_bins_follow_selective_dpo_s_ranking_in_2_percent_bins(tmp_path, monkeypatch):
    monkeypatch.setattr(audit_dpo.config, "TRAINED_MODELS", ("m", "not_pulled"))
    scores = _scores(200, np.random.default_rng(4))
    write_primary_losses(tmp_path, "m", pd.DataFrame({"prompt_id": scores.index, "dpo_loss": scores.learning_order}))
    bins = pd.read_csv(io.StringIO(agreement.bins_text(tmp_path, scores)))
    assert set(bins.model) == {"m"} and bins.pct_lo.tolist() == list(range(0, 100, 2)) and bins.pairs.sum() == 200
    assert ((bins.q25 <= bins["median"]) & (bins["median"] <= bins.q75)).all()
    assert ((bins.pct_lo <= bins["median"]) & (bins["median"] <= bins.pct_lo + 2)).all()  # the same ranking: y = x


def test_the_outputs_are_the_report_and_the_rank_bins_from_the_same_orders(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "BOOTSTRAP_REPLICATES", 20)
    monkeypatch.setattr(audit_dpo.config, "TRAINED_MODELS", ("m",))
    rng = np.random.default_rng(5)
    orders = {config.PRIMARY_ORDER: _scores(100, rng), "gemma": _scores(100, rng)}
    monkeypatch.setattr(agreement, "load_orders", lambda: orders)
    scores = orders[config.PRIMARY_ORDER]
    write_primary_losses(tmp_path, "m", pd.DataFrame({"prompt_id": scores.index, "dpo_loss": -scores.learning_order}))
    texts = agreement.outputs(tmp_path)
    assert list(texts) == [agreement.OUT, agreement.BINS]
    assert set(json.loads(texts[agreement.OUT])["our_runs"]) == {f"m {config.PRIMARY_LOSSES}"}
    assert texts[agreement.BINS] == agreement.bins_text(tmp_path, scores)


def test_main_stops_before_writing_when_no_per_pair_losses_are_pulled(tmp_path, monkeypatch):
    monkeypatch.setattr(audit_dpo.config, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(agreement, "OUT", tmp_path / "results" / "analysis_agreement.json")
    with pytest.raises(SystemExit, match="no per-pair losses pulled into runs/"):
        agreement.main()
    assert not agreement.OUT.exists()
