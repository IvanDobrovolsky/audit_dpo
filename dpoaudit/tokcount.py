"""Local prompt-token counts for the open-weight judges (no weights, CPU only).

J1, Mistral-Small-3.2 (tekken v11). The pinned revision ships only ``tekken.json`` (no
``tokenizer.json``, no chat template), and ``mistral-common`` is not in the lock. ``TiktokenBPE`` is a
pure-Python re-implementation of tiktoken's byte-pair merge (leftmost lowest-rank pair first), which
is what mistral-common's ``Tekkenizer`` runs. Inner vocabulary = first ``default_vocab_size -
default_num_special_tokens`` entries; token id = rank + num_special_tokens. Chat format [assumed,
mistral-common instruct v7+]: ``<s>[SYSTEM_PROMPT]sys[/SYSTEM_PROMPT][INST]user[/INST]``, i.e.
5 control tokens + tokens(system) + tokens(user).

J3, Llama-3.3-70B (Novita). Llama-3.3's files are gated (licence not accepted), so the
Llama-3.1-70B-Instruct ``tokenizer.json`` is used as a FLAGGED PROXY: its base BPE ranks are
byte-identical to 3.3's (same ``original/tokenizer.model`` LFS oid). The chat string reproduces the
3.1 ``chat_template`` for [system, user] with ``add_generation_prompt``: the fixed
"Cutting Knowledge Date: December 2023 / Today Date: 26 Jul 2024" preamble and ``|trim`` of both
messages.

Hard bound used for the census: every byte-level BPE token covers >= 1 byte, so
tokens <= UTF-8 bytes of the formatted string (Llama) and <= 5 + bytes(system) + bytes(user) (tekken).

``TiktokenBPE`` is validated against HF ``tokenizers`` by loading Llama's tiktoken file
(``original/tokenizer.model``) with Llama's split pattern and comparing ids (tests + S0 report).
"""

from __future__ import annotations

import base64
import json
from functools import lru_cache
from pathlib import Path

import regex

from . import constants

LLAMA3_PATTERN = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
_INF = 1 << 62


class TiktokenBPE:
    """tiktoken-compatible ``encode_ordinary`` (special-token text is treated as plain text)."""

    def __init__(self, mergeable_ranks: dict[bytes, int], pattern: str, id_offset: int = 0):
        self.ranks = mergeable_ranks
        self.pattern = regex.compile(pattern)
        self.id_offset = id_offset
        self._cache: dict[bytes, tuple[int, ...]] = {}

    def _bpe(self, piece: bytes) -> tuple[int, ...]:
        ranks = self.ranks
        r = ranks.get(piece)
        if r is not None:
            return (r,)
        starts = list(range(len(piece) + 1))  # part k = piece[starts[k]:starts[k+1]]
        pair = [ranks.get(piece[i : i + 2], _INF) for i in range(len(piece) - 1)]
        while pair:
            m = min(pair)
            if m == _INF:
                break
            i = pair.index(m)  # leftmost lowest rank, as tiktoken
            del starts[i + 1]
            del pair[i]
            if i < len(pair):
                pair[i] = ranks.get(piece[starts[i] : starts[i + 2]], _INF)
            if i > 0:
                pair[i - 1] = ranks.get(piece[starts[i - 1] : starts[i + 1]], _INF)
        return tuple(ranks[piece[starts[k] : starts[k + 1]]] for k in range(len(starts) - 1))

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        cache = self._cache
        for m in self.pattern.finditer(text):
            piece = m.group().encode("utf-8")
            ids = cache.get(piece)
            if ids is None:
                ids = self._bpe(piece)
                if len(piece) <= 256:
                    cache[piece] = ids
            out.extend(ids)
        if self.id_offset:
            return [i + self.id_offset for i in out]
        return out

    def count(self, text: str) -> int:
        n = 0
        cache = self._cache
        for m in self.pattern.finditer(text):
            piece = m.group().encode("utf-8")
            ids = cache.get(piece)
            if ids is None:
                ids = self._bpe(piece)
                if len(piece) <= 256:
                    cache[piece] = ids
            n += len(ids)
        return n


# ------------------------------------------------------------------------------- J1: tekken
MISTRAL_CHAT_OVERHEAD = 5  # <s> [SYSTEM_PROMPT] [/SYSTEM_PROMPT] [INST] [/INST]


@lru_cache(maxsize=1)
def tekken(path: str | None = None) -> TiktokenBPE:
    p = Path(path) if path else constants.repo_path(constants.load()["tokenizers"]["J1_mistral_tekken"]["local"])
    t = json.loads(p.read_text(encoding="utf-8"))
    cfg = t["config"]
    n_special = cfg["default_num_special_tokens"]
    n_inner = cfg["default_vocab_size"] - n_special
    ranks = {}
    for v in t["vocab"][:n_inner]:
        ranks[base64.b64decode(v["token_bytes"])] = v["rank"]
    if len(ranks) != n_inner:
        raise AssertionError("tekken inner vocabulary has duplicate byte strings")
    specials = {s["token_str"]: s["rank"] for s in t["special_tokens"]}
    for name, rank in (("<s>", 1), ("[INST]", 3), ("[/INST]", 4), ("[SYSTEM_PROMPT]", 17), ("[/SYSTEM_PROMPT]", 18)):
        if specials.get(name) != rank:
            raise AssertionError(f"tekken special token {name} is not id {rank}")
    return TiktokenBPE(ranks, cfg["pattern"], id_offset=n_special)


def mistral_prompt_tokens(system: str, user: str) -> int:
    tk = tekken()
    return MISTRAL_CHAT_OVERHEAD + tk.count(system) + tk.count(user)


def mistral_byte_bound(system: str, user: str) -> int:
    return MISTRAL_CHAT_OVERHEAD + len(system.encode("utf-8")) + len(user.encode("utf-8"))


# ------------------------------------------------------------------------------- J3 proxy: Llama-3.1
def llama_chat_string(system: str, user: str, date_string: str | None = None) -> str:
    d = constants.load()["tokenizers"]["J3_proxy_llama31"]["date_string"] if date_string is None else date_string
    return (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        "Cutting Knowledge Date: December 2023\n"
        f"Today Date: {d}\n\n"
        f"{system.strip()}<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|>\n\n{user.strip()}<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )


@lru_cache(maxsize=1)
def llama_tokenizer(path: str | None = None):
    from tokenizers import Tokenizer

    p = path or str(constants.repo_path(constants.load()["tokenizers"]["J3_proxy_llama31"]["tokenizer_json"]))
    return Tokenizer.from_file(p)


def llama_prompt_tokens_batch(pairs: list[tuple[str, str]]) -> list[int]:
    tok = llama_tokenizer()
    enc = tok.encode_batch([llama_chat_string(s, u) for s, u in pairs], add_special_tokens=False)
    return [len(e.ids) for e in enc]


def llama_byte_bound(system: str, user: str) -> int:
    return len(llama_chat_string(system, user).encode("utf-8"))


@lru_cache(maxsize=1)
def llama_tiktoken(path: str | None = None) -> TiktokenBPE:
    """Llama-3.1 ``original/tokenizer.model`` (tiktoken format) with Llama-3's split pattern."""
    p = (
        Path(path)
        if path
        else constants.repo_path(constants.load()["tokenizers"]["J3_proxy_llama31"]["tiktoken_model"])
    )
    ranks = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            tok, rank = line.split()
            ranks[base64.b64decode(tok)] = int(rank)
    return TiktokenBPE(ranks, LLAMA3_PATTERN)


LLAMA_SPECIAL_RE = regex.compile(
    r"<\|(?:begin_of_text|end_of_text|start_header_id|end_header_id|eot_id|eom_id|python_tag|finetune_right_pad_id|reserved_special_token_\d+)\|>"
)


def llama_special_strings(text: str) -> list[str]:
    """Llama special-token strings inside content (they would be parsed as control tokens)."""
    return LLAMA_SPECIAL_RE.findall(text)


MISTRAL_CONTROL_RE = regex.compile(
    r"\[(?:/?INST|/?SYSTEM_PROMPT|/?AVAILABLE_TOOLS|/?TOOL_RESULTS|TOOL_CALLS|IMG|IMG_BREAK|IMG_END|PREFIX|MIDDLE|SUFFIX|TOOL_CONTENT)\]|</?s>"
)


def mistral_control_strings(text: str) -> list[str]:
    """Mistral control-token strings inside content (mistral-common encodes them as plain text)."""
    return MISTRAL_CONTROL_RE.findall(text)
