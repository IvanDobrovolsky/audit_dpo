import pytest

from dpoaudit import constants, tokcount
from dpoaudit.tokcount import TiktokenBPE


def _toy(pattern=r"\S+|\s+"):
    ranks = {bytes([b]): b for b in range(256)}
    for i, tok in enumerate([b"aa", b"ab", b"bc", b"abc", b"aaa"], start=256):
        ranks[tok] = i
    return TiktokenBPE(ranks, pattern)


def test_bpe_whole_piece_shortcut_and_leftmost_merge():
    t = _toy()
    assert t.encode("abc") == [259]  # whole piece in vocab
    assert t.encode("aaaa") == [256, 256]  # leftmost 'aa' first, then 'aa'
    assert t.encode("aab") == [256, ord("b")]  # 'aa' (256) beats 'ab' (257)
    assert t.encode("bcab") == [258, 257]
    assert t.count("ab ab") == 3


def test_bpe_unknown_merges_fall_back_to_bytes():
    t = _toy()
    assert t.encode("xyz") == [ord("x"), ord("y"), ord("z")]
    assert t.encode("é") == list("é".encode())


LLAMA = constants.repo_path(constants.load()["tokenizers"]["J3_proxy_llama31"]["tokenizer_json"])
TEKKEN = constants.repo_path(constants.load()["tokenizers"]["J1_mistral_tekken"]["local"])
TRICKY = [
    "Hello, world!",
    "  leading and trailing  ",
    "line1\n\n\nline2\r\n",
    "numbers 1234567 and 3.14159",
    "émigré naïve façade 日本語のテキスト 😀🚀",
    "def f(x):\n    return x**2  # comment\n",
    "a" * 300,
    "=" * 120 + "\n",
    "I'm you're they've we'll it's",
    "<response_A>\n</response_A>",
    "\t\ttabs\t",
    "Ünïcödé ÀÉÎ Œuvre",
    "x​y",
    "",
]


@pytest.mark.skipif(not LLAMA.exists(), reason="Llama tokenizer files not present")
def test_pure_python_bpe_matches_hf_tokenizers_on_llama():
    tt, hf = tokcount.llama_tiktoken(), tokcount.llama_tokenizer()
    for s in TRICKY:
        assert tt.encode(s) == hf.encode(s, add_special_tokens=False).ids, s


@pytest.mark.skipif(not LLAMA.exists(), reason="Llama tokenizer files not present")
def test_llama_chat_string_and_bound():
    s = tokcount.llama_chat_string("  sys ", "user\n")
    assert s.startswith(
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\nsys<|eot_id|>"
    )
    assert s.endswith(
        "<|start_header_id|>user<|end_header_id|>\n\nuser<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    )
    n = tokcount.llama_prompt_tokens_batch([("sys", "user text")])[0]
    assert n <= tokcount.llama_byte_bound("sys", "user text")
    assert tokcount.llama_prompt_tokens_batch([("", "")]) == [35]


@pytest.mark.skipif(not TEKKEN.exists(), reason="tekken.json not present")
def test_tekken_ids_and_chat_count():
    tk = tokcount.tekken()
    ids = tk.encode("Hello world")
    assert all(i >= 1000 for i in ids)  # inner ids are offset by 1,000 special tokens
    assert tokcount.mistral_prompt_tokens("sys", "Hello world") == 5 + tk.count("sys") + len(ids)
    for s in TRICKY:
        assert tk.count(s) <= len(s.encode()) or s == ""
        assert tokcount.mistral_prompt_tokens("s", s) <= tokcount.mistral_byte_bound("s", s)


def test_special_string_detectors():
    assert tokcount.llama_special_strings("x <|eot_id|> y") == ["<|eot_id|>"]
    assert tokcount.llama_special_strings("<|endoftext|>") == []
    assert tokcount.mistral_control_strings("a </s> [INST] b") == ["</s>", "[INST]"]
