"""Tests of labelling/rater.py and labelling/rater.html: what the server sends, and that the page's CSV reads back as written."""

import io
import json
import re
import shutil
import subprocess

import pandas as pd
import pytest

from experiment_01_judge_panel import config, score
from experiment_01_judge_panel.labelling import rater

TEXTS = ['say "hi", then\nstop', "=1+1", "ünïcode, 中文 and </script>", "-x\r\ny", ""]


def sheet():
    """Return a sheet like audit.label_rows writes, with texts that break naive CSV and HTML."""
    n = len(TEXTS)
    return pd.DataFrame(
        {
            "id": [f"x{i:06d}" for i in range(n)],
            "instruction": TEXTS,
            "response_A": TEXTS[::-1],
            "response_B": [t + "!" for t in TEXTS],
            "label": "",
        }
    )


def test_the_server_sends_the_page_and_the_pairs_without_labels():
    files = rater.routes(sheet())
    assert set(files) == {"/", "/sheet.json"}
    pairs = json.loads(files["/sheet.json"][1])
    assert [list(p) for p in pairs] == [["id", "instruction", "response_A", "response_B"]] * len(TEXTS)
    assert [p["instruction"] for p in pairs] == TEXTS and files["/"][1] == rater.PAGE.read_bytes()


def test_the_page_loads_nothing_from_outside_and_downloads_the_label_files_header():
    page = rater.PAGE.read_text(encoding="utf-8")
    assert not re.search(r"https?://|<link|src=", page)
    committed = (config.FOLDER / "labelling" / "rater1.csv").read_text(encoding="utf-8").splitlines()[0]
    assert re.search(r'const HEADER = "([^"]+)"', page).group(1) == committed


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_the_csv_the_page_downloads_reads_back_as_the_sheet(tmp_path, monkeypatch):
    page = rater.PAGE.read_text(encoding="utf-8")
    code = "\n".join(re.search(p, page, re.S).group(0) for p in (r"const HEADER = .*?;", r"function field\(.*?\n}"))
    rows = sheet().assign(label=["A", "B", "A", "B", "A"])
    script = f"""{code}
const rows = {rows.to_json(orient="records")};
const lines = rows.map((r) => [r.id, r.instruction, r.response_A, r.response_B, r.label].map(field).join(","));
process.stdout.write([HEADER, ...lines].join("\\n") + "\\n");"""
    out = subprocess.run(["node", "-e", script], capture_output=True, check=True).stdout.decode("utf-8")
    back = pd.read_csv(io.StringIO(out), dtype=str, keep_default_na=False)
    pd.testing.assert_frame_equal(back, rows)
    for author in score.config.AUTHORS:
        (tmp_path / f"{author}.csv").write_text(out, encoding="utf-8")
    monkeypatch.setattr(score.config, "LABELS", tmp_path)
    assert score.read_labels().rater1.tolist() == ["A", "B", "A", "B", "A"]


MARKDOWN_CASES = {
    "<script>alert(1)</script> & 'x'": "<p>&lt;script&gt;alert(1)&lt;/script&gt; &amp; &#39;x&#39;</p>",
    "```py\nif a < b:\n    print('**x**')\n```": "<pre><code>if a &lt; b:\n    print(&#39;**x**&#39;)</code></pre>",
    "1. **one**\n2. `two`": '<div class="li" style="padding-left:0em">1. <strong>one</strong></div>'
    '<div class="li" style="padding-left:0em">2. <code>two</code></div>',
    "# Title\ntext *it* 2 * 3": '<p class="h">Title</p><p>text <em>it</em> 2 * 3</p>',
    "| a | b |\n|---|---|\n| 1 | <i> |": "<table><tr><th>a</th><th>b</th></tr><tr><td>1</td><td>&lt;i&gt;</td></tr></table>",
}
TAGS = {"p", "br", "strong", "em", "code", "pre", "div", "table", "tr", "th", "td", "blockquote", "hr"}


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_the_page_renders_markdown_and_never_lets_a_text_add_its_own_html():
    page = rater.PAGE.read_text(encoding="utf-8")
    code = re.search(r"// markdown: begin(.*)// markdown: end", page, re.S).group(1)
    noise = "".join(f"{c}x" for c in "<>&\"'`*|#->[]()_~!/\n" * 40)
    texts = [*MARKDOWN_CASES, noise, noise[::-1], "|x", "```", "- a\n  - b\n\n> q\n---"]
    script = f"{code}\nprocess.stdout.write(JSON.stringify({json.dumps(texts)}.map(markdown)));"
    out = json.loads(subprocess.run(["node", "-e", script], capture_output=True, check=True).stdout)
    assert out[: len(MARKDOWN_CASES)] == list(MARKDOWN_CASES.values())
    for html in out:
        assert set(re.findall(r"</?([a-zA-Z][\w-]*)", html)) <= TAGS
        assert not re.search(r"<[^>]*\son\w+=", html)
