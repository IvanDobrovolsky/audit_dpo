"""Tests of approvals.py: the build checks and the approval file in force, on a synthetic census."""

import datetime as dt
import json

import pytest
from test_build_requests import build_census
from test_send_requests import NOW, approve

import approvals


@pytest.fixture
def run_dir(monkeypatch, tmp_path):
    """A synthetic census built as if from a clean commit."""
    return build_census(monkeypatch, tmp_path)[0]


def test_a_valid_approval_is_accepted(run_dir):
    approve(run_dir, "01.json", cap_usd="bad")
    m = approve(run_dir, "02.json")
    a = approvals.load_approval(run_dir, approvals.check_build(run_dir), NOW)
    assert a["file"] == "approvals/02.json" and a["cap_usd"] == 1.0 and a["approved_by"] == "test"
    assert approvals.check_build(run_dir)["requests_sha256"] == m["requests_sha256"]


@pytest.mark.parametrize(
    "over,match",
    [
        ({"run_id": "other"}, "run_id differs"),
        ({"requests_sha256": "0" * 64}, "requests_sha256 differs"),
        ({"approved_by": " "}, "approved_by is empty"),
        ({"cap_usd": None}, "finite number above 0"),
        ({"cap_usd": 0}, "finite number above 0"),
        ({"cap_usd": -1}, "finite number above 0"),
        ({"cap_usd": True}, "finite number above 0"),
        ({"cap_usd": 80.01}, "above the limit of 80"),
        ({"expires_utc": (NOW - dt.timedelta(seconds=1)).isoformat()}, "expired"),
        ({"expires_utc": (NOW + dt.timedelta(hours=1)).replace(tzinfo=None).isoformat()}, "UTC offset"),
        ({"approved_utc": (NOW + dt.timedelta(minutes=5)).isoformat()}, "in the future"),
        ({"expires_utc": (NOW + dt.timedelta(hours=25)).isoformat()}, "more than 24 h"),
    ],
)
def test_a_bad_approval_is_refused(run_dir, over, match):
    approve(run_dir, **over)
    with pytest.raises(SystemExit, match=match):
        approvals.load_approval(run_dir, approvals.check_build(run_dir), NOW)


def test_approval_files_must_exist_parse_and_be_numbered(run_dir):
    with pytest.raises(SystemExit, match="no approval file"):
        approvals.newest_approval(run_dir)
    approve(run_dir, "01.json")
    approve(run_dir, "10.json", cap_usd=2.0)
    approve(run_dir, "09.json", cap_usd=3.0)
    assert approvals.newest_approval(run_dir).name == "10.json"
    for text, match in [('{"cap_usd": NaN}', "11.json holds NaN"), ('{"cap_usd": 1,}', "not valid JSON")]:
        (run_dir / "approvals" / "11.json").write_text(text)
        with pytest.raises(SystemExit, match=match):
            approvals.load_approval(run_dir, approvals.check_build(run_dir), NOW)
    (run_dir / "approvals" / "11.json").write_text("[1]")
    with pytest.raises(SystemExit, match="not a JSON object"):
        approvals.load_approval(run_dir, approvals.check_build(run_dir), NOW)
    for name in ("approval.json", "1.json"):
        (run_dir / "approvals" / name).write_text("{}")
        with pytest.raises(SystemExit, match="named 01.json"):
            approvals.newest_approval(run_dir)
        (run_dir / "approvals" / name).unlink()


def test_a_changed_or_uncommitted_build_is_refused(run_dir, tmp_path):
    good = json.loads((run_dir / "manifest.json").read_text())
    edits = [
        {"git": {**good["git"], "dirty": True}},
        {"git": {**good["git"], "code_uncommitted": ["experiment_01_judge_panel/config.py"]}},
        {"git": {"commit": None, "dirty": None, "code_uncommitted": None}},
    ]
    for edit in edits:
        (run_dir / "manifest.json").write_text(json.dumps(good | edit))
        with pytest.raises(SystemExit, match="uncommitted code"):
            approvals.check_build(run_dir)
    (run_dir / "manifest.json").write_text(json.dumps(good))
    with open(run_dir / "requests.jsonl", "a") as f:
        f.write("\n")
    with pytest.raises(SystemExit, match="requests.jsonl changed"):
        approvals.check_build(run_dir)
    with pytest.raises(SystemExit, match="build the run first"):
        approvals.check_build(tmp_path / "nothing")


def test_code_edited_since_the_build_does_not_block_a_resume(run_dir):
    good = json.loads((run_dir / "manifest.json").read_text())
    edited = {p: "0" * 64 for p in good["code_sha256"]}  # every code file differs from its hash at the build
    (run_dir / "manifest.json").write_text(json.dumps(good | {"code_sha256": edited}))
    assert approvals.check_build(run_dir)["code_sha256"] == edited
