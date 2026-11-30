"""Tests of estimate_judging_cost.py: the cost of a run's calls, and the estimate file, with no call sent."""

import json

import pytest

from experiment_02_label_swap import benchmark_jobs, config, estimate_judging_cost


def job(benchmark, chars, messages=True):
    """Return one judge call whose messages hold this many characters (none when it needs no call)."""
    sent = [{"role": "user", "content": "x" * chars}] if messages else []
    return benchmark_jobs.Job(
        benchmark=benchmark, prompt_id="p", turn=1, messages=sent, unjudged=None if messages else 1.5
    )


def test_the_cost_is_the_input_and_output_tokens_at_the_pinned_prices():
    jobs = [job("alpaca_eval", 4000), job("alpaca_eval", 0, messages=False), job("mt_bench", 8000)]
    cost = estimate_judging_cost.costs(jobs)
    # GPT-4o at $2.5 / $10 per M: AlpacaEval 1,000 input tokens and 1 output token; MT-Bench 2,000 in, ~190 or 2,048 out
    assert cost["gpt-4o/alpaca_eval"] == pytest.approx(
        {"calls": 1, "usd": 1000 * 2.5e-6 + 1e-5, "usd_at_most": 1000 * 2.5e-6 + 1e-5}
    )
    assert cost["gpt-4o/mt_bench"] == pytest.approx(
        {"calls": 1, "usd": 2000 * 2.5e-6 + 762 / 4 * 1e-5, "usd_at_most": 2000 * 2.5e-6 + 2048 * 1e-5}
    )
    assert cost["grok-4.20/mt_bench"]["usd"] == pytest.approx(2000 * 1.25e-6 + 762 / 4 * 2.5e-6)


def test_the_estimate_prices_the_cap_and_each_pulled_run(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "EVAL", tmp_path / "eval")
    monkeypatch.setattr(benchmark_jobs, "stand_in", lambda reply: {})
    monkeypatch.setattr(benchmark_jobs, "jobs", lambda generations: [job("alpaca_eval", 4000)])
    monkeypatch.setattr(benchmark_jobs, "pulled_runs", lambda: {"qwen3-0.6b/sft/seed42": [job("mt_bench", 8)]})
    estimate_judging_cost.main()
    written = json.loads((tmp_path / "eval" / "cost_estimate.json").read_text(encoding="utf-8"))
    assert list(written) == ["cap", "qwen3-0.6b/sft/seed42"]
    assert (
        written["cap"]["gpt-4o/alpaca_eval"]["calls"] == 1
        and written["qwen3-0.6b/sft/seed42"]["gpt-4o/mt_bench"]["calls"] == 1
    )
