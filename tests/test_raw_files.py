"""Tests of raw_files.py: a raw pin must name a commit, and a download writes its file whole, once, or not at all."""

import httpx
import pydantic
import pytest

from audit_dpo import config, raw_files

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
    assert raw_files.download(client(gets), pin).read_text() == "file"
    raw_files.download(client(gets), pin)
    assert gets == [URL] and [p.name for p in pin.path.parent.iterdir()] == ["a_b.txt"]


def test_a_failed_download_leaves_no_file(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    pin = config.RawPin(url=URL)
    with pytest.raises(httpx.HTTPStatusError):
        raw_files.download(client([], status=404), pin)
    assert not pin.path.exists()
