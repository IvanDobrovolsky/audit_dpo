"""Tests of audit_dpo/huggingface.py with a fake HfApi and fake raw-file server; conftest.py blocks the network."""

import io
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import httpx
import pandas as pd
import pyarrow as pa
import pydantic
import pytest
from conftest import REV
from huggingface_hub import CommitOperationDelete

from audit_dpo import config, huggingface

TOKEN = "hf_test_token_never_shown"
PIN = config.Pin(repo="org/ds", revision=REV, file="data/t.csv")


class FakeHub:
    """A stand-in for HfApi that keeps one dataset's files in memory and records every call and token."""

    def __init__(self):
        self.files, self.calls, self.tokens = {"data/t.csv": b"a,b\n1,2\n"}, [], []

    def __call__(self, token=None):
        self.tokens.append(token)
        return self

    def hf_hub_download(self, repo_id, filename, *, repo_type, revision, local_dir):
        self.calls.append(("download", repo_id, filename, repo_type, revision))
        path = Path(local_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.files[filename])
        return str(path)

    def create_repo(self, repo_id, *, repo_type, private, exist_ok):
        self.calls.append(("create_repo", repo_id, repo_type, private, exist_ok))

    def create_commit(self, repo_id, operations, *, commit_message, repo_type, parent_commit=None):
        self.calls.append(("commit", repo_id, repo_type, commit_message))
        for op in operations:
            if isinstance(op, CommitOperationDelete):
                self.files = {path: x for path, x in self.files.items() if not path.startswith(op.path_in_repo)}
            else:
                self.files[op.path_in_repo] = op.path_or_fileobj
        return SimpleNamespace(oid=f"commit{len(self.calls)}")


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """Return a fake hub in place of HfApi, with the repo root and the token file under tmp_path."""
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    token_file = tmp_path / "secrets" / "hf"
    token_file.parent.mkdir()
    token_file.write_text(TOKEN + "\n")
    monkeypatch.setattr(config, "HF_TOKEN_FILE", str(token_file))
    fake = FakeHub()
    monkeypatch.setattr(huggingface, "HfApi", fake)
    return fake


def test_download_writes_the_pinned_file_once(hub, tmp_path):
    path = huggingface.download(PIN)
    assert path == tmp_path / f"data/hf/datasets/org/ds/{REV}/data/t.csv" and path.read_bytes() == b"a,b\n1,2\n"
    assert hub.calls == [("download", "org/ds", "data/t.csv", "dataset", REV)] and hub.tokens == [None]
    assert huggingface.download(PIN) == path and len(hub.calls) == 1


def test_upload_commits_every_file_to_the_public_dataset_with_the_token(hub):
    commit = huggingface.upload("length-subsets", {"README.md": "# Card\n", "t.csv": "κ\n1\n"})
    repo_id = f"{config.HF_ORG}/length-subsets"
    assert hub.calls == [
        ("create_repo", repo_id, "dataset", False, True),
        ("commit", repo_id, "dataset", "Upload README.md, t.csv"),
    ]
    assert hub.files["README.md"] == b"# Card\n" and hub.files["t.csv"] == "κ\n1\n".encode()
    assert commit == "commit2" and hub.tokens == [TOKEN]


def test_upload_deletes_the_named_folders_in_the_same_commit(hub):
    hub.files |= {"eval/old/a.jsonl": b"x", "eval/gpt-4o/a.jsonl": b"y"}
    huggingface.upload("eval", {"README.md": "# Card\n"}, ["eval/old/"])
    assert sorted(hub.files) == ["README.md", "data/t.csv", "eval/gpt-4o/a.jsonl"]
    assert hub.calls[-1] == ("commit", f"{config.HF_ORG}/eval", "dataset", "Upload README.md; delete eval/old/")


def test_upload_logs_the_commit_to_pin(hub, logs):
    huggingface.upload("ds", {"t.csv": "x\n"})
    assert f"published {config.HF_ORG}/ds at commit commit2" in "\n".join(logs())


def test_a_file_with_the_account_id_stops_before_any_call(hub):
    leaked = json.dumps({"error": json.dumps({"user_id": "user_2abc"})}) + "\n"
    with pytest.raises(SystemExit, match="account id"):
        huggingface.upload("ds", {"eval/gpt-4o/qwen3-0.6b_sft_seed42.jsonl": leaked})
    assert hub.calls == [] and hub.tokens == []
    huggingface.check_no_account_id({"log": b'{"error": "{\\"user_id\\":\\"[removed]\\"}"}'})  # clip()'s mark


def test_an_account_id_outside_json_stops_and_code_in_a_reply_that_names_a_user_id_passes():
    for leaked in (b"user_id=user_AbCdEf1234567890ghIJkl", b"User user_AbCdEf1234567890ghIJkl not found"):
        with pytest.raises(SystemExit, match="account id"):
            huggingface.check_no_account_id({"log": leaked})
    huggingface.check_no_account_id(
        {"reply": b"['user_id' => $user_id]; where('user_id', $user_id); user_id: user_name"}
    )


def test_a_file_with_an_api_key_or_an_openai_org_or_project_id_stops_and_their_removed_marks_pass(
    monkeypatch, tmp_path
):
    (tmp_path / "openai").write_text("test-openai-key-123\n")
    monkeypatch.setattr(config, "OPENAI_KEY_FILE", str(tmp_path / "openai"))
    for leaked in (b"auth test-openai-key-123", b"in org-AbCdEf1234567890ghIJkl", b"proj_AbCdEf1234567890ghIJkl"):
        with pytest.raises(SystemExit, match="API key or account id"):
            huggingface.check_no_account_id({"log": leaked})
    huggingface.check_no_account_id({"log": b"org-[removed] proj_[removed] sk-[removed]"})


def test_upload_never_prints_or_logs_the_token(hub, capsys, caplog):
    caplog.set_level(logging.DEBUG)
    huggingface.upload("ds", {"t.csv": "x\n"})
    out, err = capsys.readouterr()
    assert TOKEN not in out + err + caplog.text


def test_upload_without_a_token_file_stops_with_one_line_before_any_call(hub, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "HF_TOKEN_FILE", str(tmp_path / "missing"))
    with pytest.raises(SystemExit, match="no Hugging Face write token in .*missing"):
        huggingface.upload("ds", {"t.csv": "x\n"})
    assert hub.calls == [] and hub.tokens == []


def test_an_upload_the_hub_refuses_stops_with_one_line(hub, monkeypatch):
    def refuse(*args, **kwargs):
        raise ConnectionError("no route to host")

    monkeypatch.setattr(hub, "create_commit", refuse, raising=False)
    with pytest.raises(SystemExit, match="/ds not updated, nothing was committed: no route to host"):
        huggingface.upload("ds", {"t.csv": "x\n"})


def test_an_upload_onto_a_revision_another_commit_followed_is_refused_naming_the_pin(hub, monkeypatch):
    def moved(repo_id, operations, *, commit_message, repo_type, parent_commit=None):
        assert parent_commit == REV
        raise OSError("412 Precondition Failed: a commit has happened since")

    monkeypatch.setattr(hub, "create_commit", moved, raising=False)
    with pytest.raises(SystemExit, match=f"happened since; it must still be at the pinned {REV[:7]}: pull main"):
        huggingface.upload("ds", {"t.csv": "x\n"}, parent=REV)


def test_a_download_that_fails_stops_make_data_with_one_line(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(config, "INPUTS", {"b": config.Pin(repo="org/ds", revision=REV, file="b.csv")})
    monkeypatch.setattr(config, "RAW_INPUTS", {})
    monkeypatch.setattr(config, "REVISIONS", {})

    def offline(pin):
        raise FileNotFoundError("cannot reach the Hub")

    monkeypatch.setattr(huggingface, "download", offline)
    with pytest.raises(SystemExit, match="could not download b .FileNotFoundError.; check the network"):
        huggingface.main()


def test_main_downloads_only_the_missing_pins(tmp_path, monkeypatch, logs):
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(
        config, "INPUTS", {name: config.Pin(repo="org/ds", revision=REV, file=f"{name}.csv") for name in "ab"}
    )
    config.INPUTS["a"].folder.mkdir(parents=True)
    config.INPUTS["a"].path.write_text("x\n")
    monkeypatch.setattr(config, "RAW_INPUTS", {"c": config.RawPin(url=URL)})
    monkeypatch.setattr(config, "REVISIONS", {})
    fetched = []
    monkeypatch.setattr(huggingface, "download", lambda pin: fetched.append(pin.file) or pin.path)
    monkeypatch.setattr(huggingface, "download_raw", lambda http, pin: fetched.append(pin.url) or pin.path)
    huggingface.main()
    assert fetched == ["b.csv", URL]
    assert logs() == [
        f"downloaded b: data/hf/datasets/org/ds/{REV}/b.csv",
        f"downloaded c: data/raw/{URL.removeprefix('https://')}",
        "3 pinned inputs in data/, 2 downloaded now",
    ]


def test_a_pin_names_a_commit_not_a_branch():
    with pytest.raises(pydantic.ValidationError, match="revision"):
        config.Pin(repo="org/ds", revision="main", file="t.csv")


def test_a_table_becomes_parquet_with_the_schema_types_and_a_wrong_type_is_refused():
    schema = pa.schema([("name", pa.string()), ("cost", pa.float64())])
    table = pd.DataFrame({"name": ["a", None], "cost": [0, 0.25]})
    back = pd.read_parquet(io.BytesIO(huggingface.parquet(table, schema)))
    assert back.name[0] == "a" and back.name.isna().tolist() == [False, True]
    assert back.cost.tolist() == [0.0, 0.25] and back.cost.dtype == "float64"
    with pytest.raises((pa.ArrowInvalid, pa.ArrowTypeError)):
        huggingface.parquet(table.assign(name=[1, ["x"]]), schema)


def test_a_card_table_is_github_markdown():
    rows = pd.DataFrame({"Judge": ["claude", "llama"], "Cost (USD)": ["9.82", "12.70"]})
    assert (
        huggingface.markdown_table(rows)
        == "| Judge | Cost (USD) |\n| --- | --- |\n| claude | 9.82 |\n| llama | 12.70 |"
    )


URL = "https://raw.githubusercontent.com/owner/repo/0123456789abcdef0123456789abcdef01234567/src/a_b.txt"


SPACE = "https://huggingface.co/spaces/owner/space/resolve/0123456789abcdef0123456789abcdef01234567/data/x.jsonl"


@pytest.mark.parametrize(
    "url",
    [URL.replace("0123456789abcdef0123456789abcdef01234567", "main"), SPACE.replace("/spaces", ""), "https://x.org/a"]
    + [
        URL.replace("/src/", "/../main/"),
        URL.replace("/src/", "/./"),
        URL.replace("/src/", "//"),
        URL.replace("owner", "é"),
    ]
    + [SPACE.replace("/data/", "/../main/")],
)
def test_a_raw_pin_must_name_a_commit_of_github_or_a_space(url):
    with pytest.raises(pydantic.ValidationError):
        config.RawPin(url=url)


def test_a_raw_pin_downloads_under_data_raw_by_host():
    data = config.REPO_ROOT / "data" / "raw"
    assert config.RawPin(url=URL).path == data / URL.removeprefix("https://")
    assert (
        config.RawPin(url=SPACE).path == data / "huggingface.co/spaces/owner/space/resolve" / SPACE.split("resolve/")[1]
    )


def client(gets, status=200):
    """Return a client that answers every get with the status and the text "file", recording the URLs."""

    def handle(request):
        gets.append(str(request.url))
        return httpx.Response(status, text="file")

    return httpx.Client(transport=httpx.MockTransport(handle))


def test_a_download_writes_the_file_once(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    pin, gets = config.RawPin(url=URL), []
    assert huggingface.download_raw(client(gets), pin).read_text() == "file"
    huggingface.download_raw(client(gets), pin)
    assert gets == [URL] and [p.name for p in pin.path.parent.iterdir()] == ["a_b.txt"]


def test_a_failed_download_leaves_no_file(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    pin = config.RawPin(url=URL)
    with pytest.raises(httpx.HTTPStatusError):
        huggingface.download_raw(client([], status=404), pin)
    assert not pin.path.exists()


def test_a_pinned_revision_downloads_once_into_its_own_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    pin = config.Revision(repo="org/outputs", revision=REV)
    assert pin.folder == tmp_path / "data" / "hf" / "datasets" / "org" / "outputs" / REV
    calls = []

    def fake_snapshot(repo, repo_type, revision, local_dir):
        calls.append((repo, repo_type, revision, local_dir.name))
        local_dir.mkdir(parents=True, exist_ok=True)
        if len(calls) == 1:
            raise OSError("connection reset")  # the first download stops halfway

    monkeypatch.setattr(huggingface, "snapshot_download", fake_snapshot)
    with pytest.raises(OSError):
        huggingface.download_revision(pin)
    assert not pin.folder.exists()  # a stopped download never looks finished
    assert huggingface.download_revision(pin) == pin.folder
    huggingface.download_revision(pin)
    assert calls == [("org/outputs", "dataset", REV, f"{REV}.part")] * 2


def test_an_empty_token_file_counts_as_missing(hub, monkeypatch, tmp_path):
    (tmp_path / "empty").write_text("  \n")
    monkeypatch.setattr(config, "HF_TOKEN_FILE", str(tmp_path / "empty"))
    with pytest.raises(SystemExit, match="no Hugging Face write token"):
        huggingface.upload("ds", {"t.csv": "x\n"})
    assert hub.calls == []


def test_a_model_repo_s_file_downloads_once_at_its_commit_with_no_token(monkeypatch, tmp_path):
    calls = []

    class Hub:
        def __init__(self, token):
            calls.append(token)

        def hf_hub_download(self, repo_id, filename, revision, local_dir):
            calls.append((repo_id, filename, revision))
            (local_dir / filename).parent.mkdir(parents=True)
            (local_dir / filename).write_text('{"step": 1}\n')

    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(huggingface, "HfApi", Hub)
    for _ in range(2):
        assert huggingface.model_file("auditdpo/qwen3-0.6b-sft", "run/train_log.jsonl", REV) == '{"step": 1}\n'
    assert calls == [False, ("auditdpo/qwen3-0.6b-sft", "run/train_log.jsonl", REV)]
    assert (tmp_path / "data/hf/models/auditdpo/qwen3-0.6b-sft" / REV / "run/train_log.jsonl").exists()
