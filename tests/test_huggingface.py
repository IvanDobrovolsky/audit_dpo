"""Tests of audit_dpo/huggingface.py with a fake HfApi; conftest.py blocks the network."""

import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from audit_dpo import config, huggingface

TOKEN = "hf_test_token_never_shown"
CARD = "---\nlicense: mit\n---\n# A card\n"


class FakeHub:
    """A stand-in for HfApi that keeps one dataset's files in memory and records every call."""

    def __init__(self, files=None):
        self.files, self.calls, self.token, self.n_commits = dict(files or {}), [], None, 0

    def __call__(self, token=None):
        self.token = token
        return self

    def create_repo(self, repo_id, *, repo_type, private, exist_ok):
        self.calls.append(("create_repo", repo_id, repo_type, private, exist_ok))

    def file_exists(self, repo_id, filename, *, repo_type):
        return filename in self.files

    def hf_hub_download(self, repo_id, filename, *, repo_type, revision=None, local_dir=None):
        self.calls.append(("download", repo_id, filename, repo_type, revision))
        path = Path(local_dir or self.cache) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.files[filename])
        return str(path)

    def upload_file(self, *, path_or_fileobj, path_in_repo, repo_id, repo_type, commit_message):
        data = path_or_fileobj if isinstance(path_or_fileobj, bytes) else Path(path_or_fileobj).read_bytes()
        self.files[path_in_repo] = data
        self.n_commits += 1
        self.calls.append(("upload", repo_id, path_in_repo, repo_type))
        return SimpleNamespace(oid=f"commit{self.n_commits}")


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """Return a fake hub, with the repo root and the token file under tmp_path."""
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    token_file = tmp_path / "secrets" / "hf"
    token_file.parent.mkdir()
    token_file.write_text(TOKEN + "\n")
    monkeypatch.setattr(config, "HF_TOKEN_FILE", str(token_file))
    fake = FakeHub({"data/t.csv": b"a,b\n1,2\n"})
    fake.cache = tmp_path / "cache"
    return fake


def test_download_writes_the_pinned_file_once(hub, tmp_path):
    pin = {"repo": "org/ds", "revision": "abc", "file": "data/t.csv", "local": "data/hf/org/ds/abc/data/t.csv"}
    path = huggingface.download(pin, api=hub)
    assert path == tmp_path / pin["local"] and path.read_bytes() == b"a,b\n1,2\n"
    assert hub.calls == [("download", "org/ds", "data/t.csv", "dataset", "abc")]
    assert huggingface.download(pin, api=hub) == path and len(hub.calls) == 1


def test_download_refuses_a_local_path_that_does_not_end_with_the_file(hub):
    pin = {"repo": "org/ds", "revision": "abc", "file": "data/t.csv", "local": "data/other.csv"}
    with pytest.raises(ValueError, match="must end with /data/t.csv"):
        huggingface.download(pin, api=hub)
    assert hub.calls == []


def test_upload_creates_the_public_repo_writes_the_card_once_and_returns_the_commit(hub, tmp_path):
    table = tmp_path / "table.csv"
    table.write_text("prompt_id\np1\n")
    commit = huggingface.upload("length-subsets", table, "length_subsets.csv", CARD, api=hub)
    repo_id = f"{config.HF_ORG}/length-subsets"
    assert hub.calls[0] == ("create_repo", repo_id, "dataset", False, True)
    assert hub.files["README.md"] == CARD.encode() and hub.files["length_subsets.csv"] == b"prompt_id\np1\n"
    assert commit == "commit2" and hub.token == TOKEN
    hub.calls.clear()
    assert huggingface.upload("length-subsets", table, "length_subsets.csv", CARD, api=hub) == "commit3"
    assert [c[2] for c in hub.calls if c[0] == "upload"] == ["length_subsets.csv"]
    huggingface.upload("length-subsets", table, "length_subsets.csv", CARD + "More.\n", api=hub)
    assert hub.files["README.md"] == (CARD + "More.\n").encode()


def test_upload_never_prints_or_logs_the_token(hub, tmp_path, capsys, caplog):
    caplog.set_level(logging.DEBUG)
    table = tmp_path / "table.csv"
    table.write_text("x\n")
    huggingface.upload("ds", table, "t.csv", CARD, api=hub)
    out, err = capsys.readouterr()
    assert TOKEN not in out + err + caplog.text


def test_upload_without_a_token_stops_before_any_call(hub, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "HF_TOKEN_FILE", str(tmp_path / "missing"))
    with pytest.raises(SystemExit, match="no Hugging Face token"):
        huggingface.upload("ds", tmp_path / "t.csv", "t.csv", CARD, api=hub)
    assert hub.calls == []


def test_main_downloads_every_missing_pin_and_skips_present_ones(tmp_path, monkeypatch, capsys):
    pins = {
        name: {"repo": "org/ds", "revision": "abc", "file": f"{name}.csv", "local": f"data/{name}.csv"} for name in "ab"
    }
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(config, "INPUTS", pins)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "a.csv").write_text("already here\n")
    fetched = []
    monkeypatch.setattr(huggingface, "download", lambda pin: fetched.append(pin["file"]))
    huggingface.main()
    assert fetched == ["a.csv", "b.csv"]
    assert capsys.readouterr().out.splitlines() == ["[ok] a: already present", "[ok] b: downloaded"]
