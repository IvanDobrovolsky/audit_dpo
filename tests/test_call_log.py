"""Tests of call_log.py: lines append whole, a torn line is skipped and ended, and a job is done once ok or rejected."""

import json

import pandas as pd

from audit_dpo import call_log


def test_a_torn_line_is_skipped_even_when_it_ends_in_a_brace_and_the_next_line_starts_clean(tmp_path):
    path = tmp_path / "log.jsonl"
    whole = {"job": "a", "status": "ok", "logprobs": {"content": [{"token": "m"}]}}
    call_log.append(path, whole)
    torn = json.dumps({"job": "b", "status": "ok", "logprobs": {"content": [{"token": "M"}]}})[:-3]
    assert torn.endswith("}")
    path.write_text(path.read_text(encoding="utf-8") + torn, encoding="utf-8")
    call_log.end_torn_line(path)
    call_log.append(path, {"job": "c", "status": "error"})
    assert [line["job"] for line in call_log.read_lines(path)] == ["a", "c"]
    assert call_log.read_lines(tmp_path / "missing.jsonl") == []


def test_a_job_is_done_when_its_last_line_is_ok_or_rejected():
    lines = pd.DataFrame(
        {
            "job": ["a", "a", "b", "c", "c"],
            "turn": [1, 1, 1, 1, 1],
            "status": ["error", "ok", "rejected", "ok", "error"],
        }
    )
    assert call_log.done(lines, ["job", "turn"]) == {("a", 1), ("b", 1)}
