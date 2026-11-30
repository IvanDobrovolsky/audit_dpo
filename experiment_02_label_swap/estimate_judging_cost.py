"""Estimate what judging the pulled runs' replies would cost, with no call (make experiment2:estimate_judging_cost)."""

import json
import logging

import audit_dpo.log
from experiment_02_label_swap import benchmark_jobs, config

logger = logging.getLogger(__name__)

CHARS_PER_TOKEN = 4  # under the 4.7 AlpacaEval's published GPT-4 Turbo calls show, so the estimates err high
MT_JUDGMENT_TOKENS = 762 / CHARS_PER_TOKEN  # the mean length of MT-Bench's 5,440 published GPT-4 judgments


def costs(jobs: list[benchmark_jobs.Job]) -> dict[str, dict[str, float]]:
    """Return each judge's calls and estimated USD per benchmark: typical, and with every judgment at its limit."""
    out = {}
    for judge in config.JUDGES:
        for name, judges in config.BENCHMARK_JUDGES.items():
            pin = judges[judge]
            sent = [job for job in jobs if job.benchmark == name and job.messages]
            input_usd = sum(len(m["content"]) for j in sent for m in j.messages) / CHARS_PER_TOKEN
            input_usd *= float(pin.max_price["prompt"]) / 1e6
            per_token = float(pin.max_price["completion"]) / 1e6
            typical = 1 if name == "alpaca_eval" else MT_JUDGMENT_TOKENS  # AlpacaEval's judge writes one token
            out[f"{judge}/{name}"] = {
                "calls": len(sent),
                "usd": input_usd + len(sent) * typical * per_token,
                "usd_at_most": input_usd + len(sent) * pin.max_tokens * per_token,
            }
    return out


def total(estimate: dict[str, dict[str, dict[str, float]]], judge: str) -> float:
    """Return one judge's typical estimate summed over the runs and benchmarks."""
    return sum(row["usd"] for by_judge in estimate.values() for key, row in by_judge.items() if key.startswith(judge))


def main() -> None:
    """Estimate one run with every reply at the 1,024-token cap, then each pulled run, and write the estimate."""
    cap = benchmark_jobs.jobs(benchmark_jobs.stand_in("x" * 1024 * CHARS_PER_TOKEN))
    estimate = {"cap": costs(cap)} | {run: costs(jobs) for run, jobs in benchmark_jobs.pulled_runs().items()}
    for run, by_judge in estimate.items():
        for key, row in by_judge.items():
            logger.info(
                "%s %s: %s calls, $%.2f (at most $%.2f)", run, key, row["calls"], row["usd"], row["usd_at_most"]
            )
    pulled = {run: by_judge for run, by_judge in estimate.items() if run != "cap"}
    for judge in config.JUDGES:
        logger.info("%s, %s pulled runs: $%.2f in all", judge, len(pulled), total(pulled, judge))
    config.EVAL.mkdir(parents=True, exist_ok=True)
    (config.EVAL / "cost_estimate.json").write_text(json.dumps(estimate, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
