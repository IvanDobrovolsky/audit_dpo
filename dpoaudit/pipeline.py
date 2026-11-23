"""Preparation (S0) dry run for the judge-panel calibration, offline and at $0.

Stages: 02 frame -> 03 sample -> 04 render (protocol v1.2 §8).

Writes into ``runs/<run_id>/`` (git-ignored):
- ``frame_uf.csv``                      text-free frame (60,679 rows) with rank/slice/stratum/census flags
- ``sample_manifest.jsonl``             every drawn item (primary + reserve), text sha256s, no text
- ``sample_*.csv``                      the same items per set, for reading
- ``requests/payloads.jsonl``           unique payloads (system + user) of every calibration request
- ``requests/requests_J{1,2,3}.jsonl``  every calibration request body per judge, with request_key
- ``tokens_calibration.csv``            per-payload bytes and local token counts (J1 tekken, J3 proxy)
- ``census_lengths.csv``                H50 ∪ E20: rendered byte lengths and byte bounds per pair
- ``census_tokens.csv``                 exact token counts for the census tail and a hash subsample
- ``s0_report.json``                    S0 checks (collisions, empties, lengths, endpoint rule)
- ``manifest_stage2.json``              hashes of inputs, code, templates and every output above
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import platform
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from . import battery, constants, frame, render, sampling, tokcount
from .hashspec import canonical_json, file_sha256, git_blob_sha1

SET_ORDER = ["UF", "RB2", "HS3_slight", "TIE", "C_empty", "C_null"]
CODE_FILES = [
    "dpoaudit/__init__.py",
    "dpoaudit/constants.py",
    "dpoaudit/hashspec.py",
    "dpoaudit/sampling.py",
    "dpoaudit/frame.py",
    "dpoaudit/families.py",
    "dpoaudit/battery.py",
    "dpoaudit/render.py",
    "dpoaudit/tokcount.py",
    "dpoaudit/parse.py",
    "dpoaudit/formulas.py",
    "dpoaudit/pipeline.py",
    "dpoaudit/constants.yaml",
    "pyproject.toml",
    "uv.lock",
]


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _write_jsonl(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(canonical_json(r) + "\n")
    return file_sha256(path)


def _write_csv(path: Path, df: pd.DataFrame) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n", encoding="utf-8")
    return file_sha256(path)


# =============================================================================== 02 frame
def resolve_selector() -> dict:
    sel = constants.load()["inputs"]["selector"]
    p = constants.repo_path(sel["local"])
    if p.exists():
        choice, path = "repo-pinned file (GitHub raw at the pinned commit)", p
    else:
        choice, path = "local fallback copy", constants.repo_path(sel["local_fallback"])
    sha = file_sha256(path)
    if sha != sel["sha256"]:
        raise AssertionError(f"selector sha256 {sha} != pin {sel['sha256']}")
    return {
        "choice": choice,
        "path": str(path.relative_to(constants.REPO_ROOT)),
        "sha256": sha,
        "git_blob_sha1": git_blob_sha1(path),
        "git_blob_sha1_matches_pinned_tree": git_blob_sha1(path) == sel["git_blob_sha1"],
        "source": f"https://github.com/{sel['repo']}/blob/{sel['commit']}/{sel['file']}",
    }


def _verify_input(name: str) -> dict:
    spec = constants.load()["inputs"][name]
    p = constants.repo_path(spec["local"])
    sha = file_sha256(p)
    if sha != spec["sha256"]:
        raise AssertionError(f"{name}: sha256 {sha} != pin {spec['sha256']}")
    return {
        "repo": spec["repo"],
        "revision": spec.get("revision", spec.get("commit")),
        "path": spec["local"],
        "sha256": sha,
        "matches_pin": True,
    }


def stage_frame(run_dir: Path) -> tuple[frame.FrameResult, dict]:
    info = {"inputs": {"uf_binarized": _verify_input("uf_binarized")}, "selector": resolve_selector()}
    uf = frame.load_uf(constants.repo_path(constants.load()["inputs"]["uf_binarized"]["local"]))
    sel = frame.load_selector(constants.repo_path(info["selector"]["path"]))
    fr = frame.build_frame(uf, sel)
    info["frame_checks"] = fr.checks
    info["duplicated_prompt_ids"] = fr.duplicated_ids
    info["frame_uf.csv"] = _write_csv(run_dir / "frame_uf.csv", frame.frame_table(fr.frame))
    return fr, info


# =============================================================================== 03 sample
def _uf_item(row, set_name: str, stratum: str) -> dict:
    return {
        "set": set_name,
        "stratum": stratum,
        "item_key": f"uf:{row.prompt_id}",
        "source": "uf_binarized",
        "source_id": row.prompt_id,
        "instruction": row.instruction,
        "reference": row.chosen_text,
        "other": row.rejected_text,
        "meta": {
            "uf_row": int(row.uf_row),
            "rank": int(row["rank"]) if "rank" in row.index else None,
            "learning_order": row.learning_order if "learning_order" in row.index else None,
            "score_chosen": repr(row.score_chosen),
            "score_rejected": repr(row.score_rejected),
            "lc": int(row.lc),
            "lr": int(row.lr),
        },
    }


def _attach(items: list[dict], d: sampling.Draw, by_key: dict[str, dict]) -> None:
    roles = d.role()
    for k in d.primary + d.reserve:
        it = dict(by_key[k])
        it["role"], it["pos"] = roles[k]
        it["purpose"] = d.purpose
        it["h"] = sampling.h(d.purpose, k)
        items.append(it)


def _pool_collisions(by_key: dict[str, dict]) -> set[str]:
    return {k for k, it in by_key.items() if render.item_collisions(it["instruction"], it["reference"], it["other"])}


def _record_draw(draws: dict, name: str, d: sampling.Draw, pool_collisions: set[str]) -> None:
    draws[name] = {
        "purpose": d.purpose,
        "pool": d.pool_size,
        "primary": len(d.primary),
        "reserve": len(d.reserve),
        "pool_collisions": len(pool_collisions),
        "skipped_for_collision": d.skipped,
    }


@dataclass
class BatteryDraw:
    """The calibration battery drawn by hash (protocol v1.2 §2.4): items, draw records and input checks.

    Attributes:
        items: Drawn RB2, HS3-slight and TIE items (primary and reserve), in draw order.
        draws: Per-draw record (purpose, pool size, primary and reserve counts, skipped collisions).
        rb2_info: RB2 input pin check and eligibility counts.
        hs3_info: HelpSteer3 input pin check and pool counts.
        deviations: Deviations the draw had to make (the empty HS3 tie pool).
    """

    items: list[dict]
    draws: dict[str, dict]
    rb2_info: dict
    hs3_info: dict
    deviations: list[str]


def sample_battery() -> BatteryDraw:
    """Draw the RB2, HS3-slight and TIE battery from the pinned inputs, with no UF frame needed.

    Used by the S0 dry run (``stage_sample``) and by the Stage 1 calibration (``dpoaudit/panel.py``), so
    both see the same items.

    Returns:
        The drawn battery.

    Raises:
        AssertionError: If an input differs from its pin or a pool has an unexpected size.
    """
    c = constants.load()
    pc, sc = c["purposes"], c["sample"]
    items: list[dict] = []
    draws: dict[str, dict] = {}

    def record(name: str, d: sampling.Draw, pool_collisions: set[str]) -> None:
        _record_draw(draws, name, d, pool_collisions)

    # ---- RB2 battery
    rb2_info = {"input": _verify_input("rb2")}
    rb2 = battery.load_rb2(constants.repo_path(c["inputs"]["rb2"]["local"]))
    el = battery.rb2_eligible(rb2)
    rb2_info["eligible"] = len(el.rows)
    rb2_info["eligible_by_subset"] = el.rows.subset.value_counts().sort_index().to_dict()
    rb2_info["dropped_shared_prompt"] = el.dropped_shared_prompt.key.tolist()
    for subset, n in sc["rb2"].items():
        sub = el.rows[el.rows.subset == subset]
        by_key = {}
        for r in sub.itertuples(index=False):
            p = battery.rb2_pair(r)
            by_key[p["item_key"]] = {
                "set": "RB2",
                "stratum": f"RB2_{subset}",
                "item_key": p["item_key"],
                "source": "rb2",
                "source_id": p["source_id"],
                "instruction": p["instruction"],
                "reference": p["reference"],
                "other": p["other"],
                "meta": {
                    k: v
                    for k, v in p.items()
                    if k not in ("item_key", "source_id", "instruction", "reference", "other")
                }
                | {"gated": subset in sc["rb2_gated"]},
            }
        col = _pool_collisions(by_key)
        d = sampling.draw(by_key, pc["rb2_subset"].format(subset=subset), n, n, excluded=col)
        _attach(items, d, by_key)
        record(f"RB2/{subset}", d, col)

    # ---- HS3
    hs3_info = {"input": _verify_input("hs3_train")}
    hs3 = battery.load_hs3(constants.repo_path(c["inputs"]["hs3_train"]["local"]))
    pools = battery.hs3_pools(hs3)
    hs3_info |= {
        "rows": len(hs3),
        "population_general_english_single_turn": len(pools.population),
        "exact_duplicate_rows_dropped": pools.duplicate_rows_dropped,
        "conflicting_label_rows_dropped": pools.conflicting_label_rows_dropped,
        "unique_keys_all_domains": int(hs3.key.nunique()),
        "slight_pool": len(pools.slight),
        "slight_pool_by_n_annotators": Counter(pools.slight.individual_scores.map(len)).most_common(),
        "slight_pool_by_sign": Counter(pools.slight.overall_preference).most_common(),
        "tie_pool_protocol_all_individual_zero": len(pools.tie),
        "individual_score_values_in_population": sorted(
            Counter(x for s in pools.population.individual_scores for x in s)
        ),
        "tie_split_pool_overall0_pm1_both_signs": len(pools.tie_split),
        "tie_split_pool_by_scores": Counter(
            pools.tie_split.individual_scores.map(lambda s: ",".join(map(str, sorted(s))))
        ).most_common(),
        "overall_zero_in_population": int((pools.population.overall_preference == 0).sum()),
    }
    deviations: list[str] = []

    def hs3_by_key(pool, fn, set_name, stratum):
        out = {}
        for r in pool.itertuples(index=False):
            p = fn(r)
            out[p["item_key"]] = {
                "set": set_name,
                "stratum": stratum,
                "item_key": p["item_key"],
                "source": "hs3_train",
                "source_id": p["source_id"],
                "instruction": p["instruction"],
                "reference": p["reference"],
                "other": p["other"],
                "meta": {
                    k: v
                    for k, v in p.items()
                    if k not in ("item_key", "source_id", "instruction", "reference", "other")
                },
            }
        return out

    by_key = hs3_by_key(pools.slight, battery.hs3_slight_pair, "HS3_slight", "HS3_slight")
    col = _pool_collisions(by_key)
    d = sampling.draw(by_key, pc["hs3_slight"], sc["hs3_slight"], sc["hs3_slight"], excluded=col)
    _attach(items, d, by_key)
    record("HS3_slight", d, col)

    tie_pool = pools.tie
    if len(tie_pool) < 2 * sc["tie_hs3"]:
        deviations.append(
            f"TIE-HS3: the protocol pool (every individual preference = 0) has {len(pools.tie)} rows because HS3 "
            "individual scores are never 0; the dry run uses the flagged substitute 'overall_preference = 0 with "
            f"individual scores all +-1 and both signs present' ({len(pools.tie_split)} rows). The team decides."
        )
        tie_pool = pools.tie_split
    by_key = hs3_by_key(tie_pool, battery.hs3_tie_pair, "TIE", "TIE_hs3")
    col = _pool_collisions(by_key)
    d = sampling.draw(by_key, pc["tie_hs3"], sc["tie_hs3"], sc["tie_hs3"], excluded=col, allow_short_reserve=True)
    _attach(items, d, by_key)
    record("TIE/hs3", d, col)

    ties = battery.rb2_ties_rows(rb2)
    by_key = {}
    for r in ties.itertuples(index=False):
        p = battery.rb2_tie_pair(r)
        by_key[p["item_key"]] = {
            "set": "TIE",
            "stratum": "TIE_rb2",
            "item_key": p["item_key"],
            "source": "rb2",
            "source_id": p["source_id"],
            "instruction": p["instruction"],
            "reference": p["reference"],
            "other": p["other"],
            "meta": {
                k: v for k, v in p.items() if k not in ("item_key", "source_id", "instruction", "reference", "other")
            },
        }
    col = _pool_collisions(by_key)
    d = sampling.draw(by_key, pc["tie_rb2"], sc["tie_rb2"], sc["tie_rb2"], excluded=col, allow_short_reserve=True)
    _attach(items, d, by_key)
    record("TIE/rb2", d, col)
    rb2_info["ties_rows"] = len(ties)

    return BatteryDraw(items, draws, rb2_info, hs3_info, deviations)


def stage_sample(run_dir: Path, fr: frame.FrameResult) -> tuple[list[dict], dict]:
    c = constants.load()
    pc, sc = c["purposes"], c["sample"]
    items: list[dict] = []
    draws: dict[str, dict] = {}

    def record(name: str, d: sampling.Draw, pool_collisions: set[str]) -> None:
        _record_draw(draws, name, d, pool_collisions)

    # ---- UF strata
    f = fr.frame
    for stratum, n in sc["uf"].items():
        sub = f[f.stratum == stratum]
        by_key = {f"uf:{r.prompt_id}": _uf_item(r, "UF", stratum) for _, r in sub.iterrows()}
        col = _pool_collisions(by_key)
        d = sampling.draw(
            by_key, pc["uf_stratum"].format(stratum=stratum), n, n * sc["reserve_multiplier"], excluded=col
        )
        _attach(items, d, by_key)
        record(f"UF/{stratum}", d, col)

    # ---- controls
    ce = frame.c_empty(f)
    if len(ce) != sc["c_empty_expected"]:
        raise AssertionError(f"C-empty: expected {sc['c_empty_expected']}, got {len(ce)}")
    by_key = {f"uf:{r.prompt_id}": _uf_item(r, "C_empty", "C_empty") for _, r in ce.iterrows()}
    col = _pool_collisions(by_key)
    d = sampling.draw(by_key, "c-empty", len(by_key) - len(col), 0, excluded=col)
    _attach(items, d, by_key)
    record("C_empty", d, col)

    cn = frame.c_null_pool(fr.dedup)
    if len(cn) != sc["c_null_pool_expected"]:
        raise AssertionError(f"C-null pool: expected {sc['c_null_pool_expected']}, got {len(cn)}")
    by_key = {f"uf:{r.prompt_id}": _uf_item(r, "C_null", "C_null") for _, r in cn.iterrows()}
    col = _pool_collisions(by_key)
    d = sampling.draw(by_key, pc["c_null"], sc["c_null"], 0, excluded=col)
    _attach(items, d, by_key)
    record("C_null", d, col)

    # ---- calibration battery: RB2, HS3-slight and TIE (protocol v1.2 §2.4)
    battery_draw = sample_battery()
    items += battery_draw.items
    draws.update(battery_draw.draws)
    rb2_info, hs3_info, deviations = battery_draw.rb2_info, battery_draw.hs3_info, battery_draw.deviations

    # ---- sort and write
    items.sort(key=lambda it: (SET_ORDER.index(it["set"]), it["stratum"], it["role"] != "primary", it["pos"]))
    manifest_rows = []
    for it in items:
        row = {k: it[k] for k in ("set", "stratum", "role", "pos", "item_key", "purpose", "h", "source", "source_id")}
        for fld in ("instruction", "reference", "other"):
            row[f"sha256_{fld}"] = _sha(it[fld])
            row[f"len_{fld}"] = len(it[fld])
        row["meta"] = it["meta"]
        manifest_rows.append(row)
    out = {"draws": draws, "rb2": rb2_info, "hs3": hs3_info, "deviations": deviations, "files": {}}
    out["files"]["sample_manifest.jsonl"] = _write_jsonl(run_dir / "sample_manifest.jsonl", manifest_rows)
    flat = pd.json_normalize(manifest_rows, sep=".")
    for set_name in SET_ORDER:
        part = flat[flat["set"] == set_name].dropna(axis=1, how="all")
        fname = f"sample_{set_name.lower()}.csv"
        out["files"][fname] = _write_csv(run_dir / fname, part)
    out["counts"] = {
        f"{s}/{st}/{role}": n
        for (s, st, role), n in sorted(Counter((it["set"], it["stratum"], it["role"]) for it in items).items())
    }
    return items, out


# =============================================================================== 04 render
def _requests_for_item(t: render.Templates, it: dict) -> list[dict]:
    """(order, replicate, kind, user) for one calibration item."""
    reqs = []
    if it["set"] == "C_null":
        user = render.render_pairwise(t, it["instruction"], it["reference"], it["other"], "o1")
        if user != render.render_pairwise(t, it["instruction"], it["reference"], it["other"], "o2"):
            raise AssertionError("C-null orders must be byte-identical")
        for rep in range(1, constants.load()["sample"]["c_null_replicates"] + 1):
            reqs.append({"order": "o1", "replicate": rep, "kind": "pairwise", "user": user})
        return reqs
    for order in render.ORDERS:
        reqs.append(
            {
                "order": order,
                "replicate": 1,
                "kind": "pairwise",
                "user": render.render_pairwise(t, it["instruction"], it["reference"], it["other"], order),
            }
        )
    if it["set"] == "UF" and it["stratum"].endswith("_nontie"):
        for order, resp in (("pw-ref", it["reference"]), ("pw-other", it["other"])):
            reqs.append(
                {
                    "order": order,
                    "replicate": 1,
                    "kind": "pointwise",
                    "user": render.render_pointwise(t, it["instruction"], resp),
                }
            )
    return reqs


def _empties(it: dict) -> dict:
    return {f: (it[f] == "", it[f].strip() == "") for f in ("instruction", "reference", "other")}


def stage_render(run_dir: Path, items: list[dict], fr: frame.FrameResult, run_id: str) -> dict:
    c = constants.load()
    t = render.load_templates()
    # Mistral's vendor default system prompt ships next to the pinned tekken.json
    vendor = constants.repo_path(c["tokenizers"]["J1_mistral_tekken"]["local"]).parent / "SYSTEM_PROMPT.txt"
    render.assert_not_vendor_prompt(t.system, vendor.read_text(encoding="utf-8") if vendor.exists() else None)
    sys_bytes = len(t.system.encode("utf-8"))
    primary = [it for it in items if it["role"] == "primary"]

    payloads: dict[str, dict] = {}
    reqs_by_judge: dict[str, list[dict]] = {j: [] for j in c["judges"]}
    s0_items = {"collisions": [], "llama_special_strings": [], "mistral_control_strings": [], "empty": Counter()}
    for it in primary:
        hits = render.item_collisions(it["instruction"], it["reference"], it["other"])
        if hits:
            s0_items["collisions"].append({"item_key": it["item_key"], "hits": hits})
        for fld in ("instruction", "reference", "other"):
            if it[fld] == "":
                s0_items["empty"][f"{it['set']}/{it['stratum']}/{fld}=''"] += 1
            elif it[fld].strip() == "":
                s0_items["empty"][f"{it['set']}/{it['stratum']}/{fld}=whitespace"] += 1
            if tokcount.llama_special_strings(it[fld]):
                s0_items["llama_special_strings"].append({"item_key": it["item_key"], "field": fld})
            if tokcount.mistral_control_strings(it[fld]):
                s0_items["mistral_control_strings"].append({"item_key": it["item_key"], "field": fld})
        for rq in _requests_for_item(t, it):
            user = rq.pop("user")
            if user != user.strip():
                raise AssertionError("rendered user message has outer whitespace (Llama |trim would change it)")
            psha = render.payload_sha256(t.system, user)
            payloads.setdefault(
                psha,
                {
                    "payload_sha256": psha,
                    "kind": rq["kind"],
                    "system": t.system,
                    "user": user,
                    "bytes_user": len(user.encode("utf-8")),
                },
            )
            for j in c["judges"]:
                rk = render.request_key(run_id, rq["replicate"], j, psha, it["item_key"], rq["order"])
                reqs_by_judge[j].append(
                    {
                        "request_key": rk,
                        "run_id": run_id,
                        "judge": j,
                        "item_key": it["item_key"],
                        "set": it["set"],
                        "stratum": it["stratum"],
                        "order": rq["order"],
                        "replicate": rq["replicate"],
                        "kind": rq["kind"],
                        "payload_sha256": psha,
                        "body": render.request_body(j, t.system, user),
                    }
                )

    files = {}
    files["requests/payloads.jsonl"] = _write_jsonl(run_dir / "requests" / "payloads.jsonl", list(payloads.values()))
    for j, rows in reqs_by_judge.items():
        keys = [r["request_key"] for r in rows]
        if len(set(keys)) != len(keys):
            raise AssertionError(f"{j}: duplicate request keys")
        files[f"requests/requests_{j}.jsonl"] = _write_jsonl(run_dir / "requests" / f"requests_{j}.jsonl", rows)

    # ---- token counts for every calibration payload
    plist = list(payloads.values())
    j3 = tokcount.llama_prompt_tokens_batch([(p["system"], p["user"]) for p in plist])
    tok_rows = []
    for p, n3 in zip(plist, j3, strict=True):
        tok_rows.append(
            {
                "payload_sha256": p["payload_sha256"],
                "kind": p["kind"],
                "bytes_user": p["bytes_user"],
                "bytes_system": sys_bytes,
                "chars_user": len(p["user"]),
                "j1_tokens": tokcount.mistral_prompt_tokens(p["system"], p["user"]),
                "j3proxy_tokens": n3,
                "j3proxy_byte_bound": tokcount.llama_byte_bound(p["system"], p["user"]),
            }
        )
    tok = pd.DataFrame(tok_rows)
    files["tokens_calibration.csv"] = _write_csv(run_dir / "tokens_calibration.csv", tok)
    order_index = {}
    for r in reqs_by_judge["J1"]:
        order_index.setdefault(r["payload_sha256"], (r["set"], r["stratum"], r["item_key"], r["order"]))

    # ---- census: H50 ∪ E20, both orders have equal bytes
    limit = c["judges"]["J3"]["context_tokens"] - c["max_tokens"]
    f = fr.frame[fr.frame.in_census]
    placeholder_bytes = sum(len(("{{" + k + "}}").encode()) for k in render.PAIRWISE_FIELDS)
    tmpl_bytes = len(t.pairwise.encode("utf-8")) - placeholder_bytes
    llama_wrap = tokcount.llama_byte_bound("", "")
    b_instr = f.instruction.map(lambda s: len(s.encode("utf-8")))
    b_ref = f.chosen_text.map(lambda s: len(s.encode("utf-8")))
    b_oth = f.rejected_text.map(lambda s: len(s.encode("utf-8")))
    census = pd.DataFrame(
        {
            "item_key": "uf:" + f.prompt_id,
            "slice": f.slice,
            "in_h50": f.in_h50,
            "stratum_h50": f.slice.where(f.slice != "MID", "H50x") + f.tie.map({True: "_tie", False: "_nontie"}),
            "bytes_user": tmpl_bytes + b_instr + b_ref + b_oth,
        }
    )
    census["j3proxy_byte_bound"] = census.bytes_user + sys_bytes + llama_wrap
    census["j1_byte_bound"] = census.bytes_user + sys_bytes + tokcount.MISTRAL_CHAT_OVERHEAD
    # formula check against real renders (primary UF items in the census)
    real = {
        it["item_key"]: len(render.render_pairwise(t, it["instruction"], it["reference"], it["other"], "o1").encode())
        for it in primary
        if it["set"] == "UF"
    }
    cb = census.set_index("item_key").bytes_user
    if any(cb[k] != v for k, v in real.items() if k in cb.index):
        raise AssertionError("census byte formula disagrees with rendering")
    census_coll = []
    for r in f.itertuples(index=False):
        hits = render.item_collisions(r.instruction, r.chosen_text, r.rejected_text)
        if hits:
            census_coll.append(
                {
                    "item_key": f"uf:{r.prompt_id}",
                    "stratum": r.stratum if r.slice != "MID" else "H50x",
                    "hits_case_insensitive": hits,
                    "hits_case_sensitive": render.item_collisions(
                        r.instruction, r.chosen_text, r.rejected_text, case_sensitive=True
                    ),
                }
            )
    census_special = {
        "llama_special_strings": int(
            sum(
                bool(tokcount.llama_special_strings(s))
                for col in ("instruction", "chosen_text", "rejected_text")
                for s in f[col]
            )
        ),
        "mistral_control_strings": int(
            sum(
                bool(tokcount.mistral_control_strings(s))
                for col in ("instruction", "chosen_text", "rejected_text")
                for s in f[col]
            )
        ),
    }
    files["census_lengths.csv"] = _write_csv(run_dir / "census_lengths.csv", census)

    # tail: every census pair whose Llama byte bound exceeds the limit, both orders, exact tokens
    tail = f[census.j3proxy_byte_bound.values > limit]
    # stratified hash subsample of 300 per census stratum (o1 only)
    census["h_tok"] = [sampling.h("s0-census-tokens", k) for k in census.item_key]
    sub_keys = set(census.sort_values("h_tok").groupby("stratum_h50").head(300).item_key)
    # J1 (pure-Python tekken) is counted on the subsample and the 50 largest census pairs only:
    # J1 runs on parasail/bf16 (131,072 context), far above every census byte bound.
    top_keys = set(census.nlargest(50, "bytes_user").item_key)
    rows_tok = []
    by_key = {f"uf:{r.prompt_id}": r for r in f.itertuples(index=False)}
    tail_keys = set("uf:" + tail.prompt_id)
    jobs = []
    for k in sorted(tail_keys | sub_keys | top_keys):
        r = by_key[k]
        orders = render.ORDERS if k in (tail_keys | top_keys) else ("o1",)
        for o in orders:
            jobs.append((k, o, render.render_pairwise(t, r.instruction, r.chosen_text, r.rejected_text, o)))
    j3_tail = tokcount.llama_prompt_tokens_batch([(t.system, u) for _, _, u in jobs])
    for (k, o, u), n3 in zip(jobs, j3_tail, strict=True):
        rows_tok.append(
            {
                "item_key": k,
                "order": o,
                "in_tail": k in tail_keys,
                "in_subsample": k in sub_keys,
                "in_top50_bytes": k in top_keys,
                "bytes_user": len(u.encode("utf-8")),
                "chars_user": len(u),
                "j3proxy_tokens": n3,
                "j1_tokens": tokcount.mistral_prompt_tokens(t.system, u) if (k in sub_keys or k in top_keys) else None,
            }
        )
    ct = pd.DataFrame(rows_tok).merge(census[["item_key", "stratum_h50"]], on="item_key")
    files["census_tokens.csv"] = _write_csv(run_dir / "census_tokens.csv", ct)

    # ---- S0 summary
    def mx(df, col):
        i = df[col].idxmax()
        return {
            "max": int(df[col].max()),
            "at": order_index.get(df.payload_sha256[i]) if "payload_sha256" in df else df.item_key[i],
        }

    pw = tok[tok.kind == "pairwise"]
    sub = ct[ct.in_subsample & (ct.order == "o1")]
    ratio = {
        s: {
            "n": int(len(g)),
            "bytes_per_j3proxy_token_median": round(float((g.bytes_user / g.j3proxy_tokens).median()), 3),
            "bytes_per_j1_token_median": round(float((g.bytes_user / g.j1_tokens).median()), 3),
            "j3proxy_tokens_max": int(g.j3proxy_tokens.max()),
        }
        for s, g in sub.groupby("stratum_h50")
    }
    s0 = {
        "calibration_items": len(primary),
        "calibration_payloads": len(payloads),
        "requests_per_judge": {j: len(v) for j, v in reqs_by_judge.items()},
        "requests_per_judge_by_set": {
            j: dict(sorted(Counter(r["set"] for r in v).items())) for j, v in reqs_by_judge.items()
        },
        "collisions_calibration": s0_items["collisions"],
        "collisions_census": census_coll,
        "collision_rule": "case-insensitive substring match of any template delimiter, or a {{PLACEHOLDER}}; excluded items are skipped while walking the hash ranking",
        "llama_special_strings_calibration": s0_items["llama_special_strings"],
        "mistral_control_strings_calibration": s0_items["mistral_control_strings"],
        "special_strings_census_fields": census_special,
        "empty_fields_calibration": dict(sorted(s0_items["empty"].items())),
        "empty_responses_census": {
            "chosen_empty": int((f.chosen_text == "").sum()),
            "rejected_empty": int((f.rejected_text == "").sum()),
            "chosen_whitespace_only": int(((f.chosen_text.str.strip() == "") & (f.chosen_text != "")).sum()),
            "rejected_whitespace_only": int(((f.rejected_text.str.strip() == "") & (f.rejected_text != "")).sum()),
        },
        "calibration_lengths": {
            "bytes_user_max": mx(tok, "bytes_user"),
            "j1_tokens_max": mx(tok, "j1_tokens"),
            "j3proxy_tokens_max": mx(tok, "j3proxy_tokens"),
            "j3proxy_tokens_max_pairwise": int(pw.j3proxy_tokens.max()),
            "j3proxy_tokens_max_pointwise": int(tok[tok.kind == "pointwise"].j3proxy_tokens.max()),
            "j1_tokens_over_novita_limit": int((tok.j1_tokens > limit).sum()),
            "j3proxy_tokens_over_novita_limit": int((tok.j3proxy_tokens > limit).sum()),
            "j3proxy_tokens_mean_pairwise": round(float(pw.j3proxy_tokens.mean()), 1),
            "j1_tokens_mean_pairwise": round(float(pw.j1_tokens.mean()), 1),
            "j1_minus_j3proxy_mean": round(float((tok.j1_tokens - tok.j3proxy_tokens).mean()), 2),
        },
        "census": {
            "pairs": int(len(census)),
            "bytes_user_max": int(census.bytes_user.max()),
            "j3proxy_byte_bound_max": int(census.j3proxy_byte_bound.max()),
            "j1_byte_bound_max": int(census.j1_byte_bound.max()),
            "prompt_token_limit_novita": limit,
            "pairs_with_byte_bound_over_limit": int(len(tail)),
            "tail_j3proxy_tokens_max": int(ct[ct.in_tail].j3proxy_tokens.max()) if len(tail) else None,
            "tail_pairs_over_limit_j3proxy": int(ct[ct.in_tail & (ct.j3proxy_tokens > limit)].item_key.nunique())
            if len(tail)
            else 0,
            "tail_requests_over_limit_j3proxy": int((ct.in_tail & (ct.j3proxy_tokens > limit)).sum())
            if len(tail)
            else 0,
            "top50_bytes_j1_tokens_max": int(ct[ct.in_top50_bytes].j1_tokens.max()),
            "top50_bytes_j3proxy_tokens_max": int(ct[ct.in_top50_bytes].j3proxy_tokens.max()),
            "subsample_by_stratum": ratio,
            "max_j3proxy_tokens_among_tokenised": int(ct.j3proxy_tokens.max()),
            "argmax_j3proxy": ct.loc[
                ct.j3proxy_tokens.idxmax(), ["item_key", "order", "bytes_user", "j3proxy_tokens", "j1_tokens"]
            ].to_dict(),
        },
    }
    over = s0["census"]["tail_pairs_over_limit_j3proxy"]
    s0["endpoint_rule"] = {
        "rule": "if every census request fits Novita (prompt tokens + 16 <= 12,288), all J3 calls go to novita/bf16; else all go to coreweave/fp16",
        "j3_census_requests_over_limit_proxy": over,
        "decision_on_proxy": "novita/bf16" if over == 0 else "coreweave/fp16",
        "caveat": "J3 counts use the Llama-3.1 tokenizer and chat template as a proxy for Llama-3.3 (licence not accepted); re-run with 3.3 files before freezing",
    }
    return {"s0": s0, "files": files, "template_sha256": t.sha256}


# =============================================================================== driver
def run(run_id: str, run_dir: Path) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    started = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    fr, frame_info = stage_frame(run_dir)
    items, sample_info = stage_sample(run_dir, fr)
    render_info = stage_render(run_dir, items, fr, run_id)
    (run_dir / "s0_report.json").write_text(
        json.dumps(render_info["s0"], indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
    )
    files = {"frame_uf.csv": frame_info.pop("frame_uf.csv")} | sample_info.pop("files") | render_info["files"]
    files["s0_report.json"] = file_sha256(run_dir / "s0_report.json")
    junit = run_dir / "pytest_stage2.xml"
    manifest = {
        "manifest": "dpoaudit-stage2-frame-sample-render",
        "run_id": run_id,
        "created_utc": started,
        "paid_calls": 0,
        # protocol documents named in dpoaudit/constants.yaml; None when a file is absent
        "protocol_files": {
            p: (file_sha256(constants.repo_path(p)) if constants.repo_path(p).exists() else None)
            for p in (constants.load()["protocol"]["file"], constants.load()["protocol"]["providers_file"])
        },
        "environment": {
            "python": platform.python_version(),
            "unicode_version": unicodedata.unidata_version,
            "os": platform.system(),
        },
        "seed": constants.seed(),
        "constants_sha256": constants.constants_sha256(),
        "code_sha256": {p: file_sha256(constants.repo_path(p)) for p in CODE_FILES},
        "templates_sha256": render_info["template_sha256"],
        "tokenizer_files_sha256": {
            "tekken.json": file_sha256(
                constants.repo_path(constants.load()["tokenizers"]["J1_mistral_tekken"]["local"])
            ),
            "llama31/tokenizer.json": file_sha256(
                constants.repo_path(constants.load()["tokenizers"]["J3_proxy_llama31"]["tokenizer_json"])
            ),
        },
        **frame_info,
        "sample": sample_info,
        "outputs_sha256": files,
        "pytest_junit_sha256": file_sha256(junit) if junit.exists() else None,
    }
    (run_dir / "manifest_stage2.json").write_text(
        json.dumps(manifest, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
    )
    return manifest
