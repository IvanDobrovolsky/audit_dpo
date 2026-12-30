"""Build the DPO training sets, and pack the GPU host's code with a pointer to the published sets."""

import io
import json
import logging
import sys
import tarfile

import pandas as pd

import audit_dpo.config
import audit_dpo.log
from audit_dpo import huggingface, ultrafeedback
from audit_dpo.train import config

logger = logging.getLogger(__name__)

SUBSET_COLUMNS = [c for c in audit_dpo.config.METHODS.values() if c]
INPUTS = ["uf_binarized", "uf_test", "selector", "length_subsets", "panel_pairs"]


def ranked_pairs() -> pd.DataFrame:
    """Return the 60,679 ranked pairs with the length step's subsets and the panel's slice, class and flip (0 off it)."""
    pairs = ultrafeedback.load_ranked_pairs()[["prompt_id", "instruction", "chosen_text", "rejected_text"]]
    path = audit_dpo.config.INPUTS["length_subsets"].path
    subsets = pd.read_csv(path, usecols=["prompt_id", *SUBSET_COLUMNS], dtype={"prompt_id": str})
    panel = pd.read_parquet(audit_dpo.config.INPUTS["panel_pairs"].path, columns=["prompt_id", "slice", "cls", "flip"])
    table = pairs.merge(subsets, on="prompt_id", how="left", validate="1:1")
    table = table.merge(panel, on="prompt_id", how="left", validate="1:1")
    return table.assign(flip=table.flip.fillna(0).astype(int))


def conversation(role: str, texts: pd.Series) -> list[list[dict[str, str]]]:
    """Return each text as a one-message conversation in ``role``, which TRL's trainers apply a chat template to."""
    return [[{"role": role, "content": text}] for text in texts]


def preference_table(prompt_id: pd.Series, prompt: pd.Series, chosen: pd.Series, rejected: pd.Series) -> pd.DataFrame:
    """Return pairs in TRL's conversational preference format, with prompt_id kept for tracing."""
    return pd.DataFrame(
        {
            "prompt_id": prompt_id.to_numpy(),
            "prompt": conversation("user", prompt),
            "chosen": conversation("assistant", chosen),
            "rejected": conversation("assistant", rejected),
        }
    )


def kept(pairs: pd.DataFrame, method: str) -> pd.Series:
    """Return which pairs a method keeps: its subset's, every pair, or the easy half and its classes' difficult ones."""
    if classes := audit_dpo.config.ADDED_BACK.get(method):
        return ~pairs.slice.eq(audit_dpo.config.H50) | pairs.cls.isin(classes)
    column = audit_dpo.config.METHODS[method]
    return pd.Series(True, index=pairs.index) if column is None else pairs[column].eq(1)


def training_set(pairs: pd.DataFrame, method: str) -> pd.DataFrame:
    """Return a method's pairs, sorted by prompt_id; Audit DPO and Confirmed+Flipped DPO swap the panel's flips."""
    rows = pairs[kept(pairs, method)].sort_values("prompt_id")
    swap = (rows.flip == 1) & (method in audit_dpo.config.SWAPPING)
    chosen = rows.rejected_text.where(swap, rows.chosen_text)
    rejected = rows.chosen_text.where(swap, rows.rejected_text)
    return preference_table(rows.prompt_id, rows.instruction, chosen, rejected)


def validation_set() -> pd.DataFrame:
    """Return UF-binarized's test_prefs in its own order, the dev split every method shares."""
    uf = ultrafeedback.read_uf("uf_test")
    return preference_table(uf.prompt_id, uf.instruction, uf.chosen_text, uf.rejected_text)


def check(pairs: pd.DataFrame, sets: dict[str, pd.DataFrame]) -> None:
    """Stop with one line unless the subsets and the difficult pairs' classes are filled and each set has its size."""
    if pairs[SUBSET_COLUMNS].isna().any(axis=None):
        sys.exit("bundle: a ranked pair has no row in the length step's subsets; are the pins from the same pairs?")
    n = audit_dpo.config.N_PAIRS
    difficult = pairs[pairs.slice.eq(audit_dpo.config.H50)]
    if len(difficult) != n // 2 or difficult.cls.isna().any():
        sys.exit(
            f"bundle: the panel's table does not class each of the {n // 2} difficult pairs; are the pins aligned?"
        )
    sizes = {m: len(s) for m, s in sets.items() if m in audit_dpo.config.TRAINING_SETS}
    expected = {
        m: n if c is None else n - n // 2 for m, c in audit_dpo.config.METHODS.items()
    }  # Easy-50 keeps the easier half
    expected |= {m: n - n // 2 + int(difficult.cls.isin(c).sum()) for m, c in audit_dpo.config.ADDED_BACK.items()}
    if sizes != expected:
        sys.exit(f"bundle: training set sizes {sizes} are not {expected}")


def manifest(pairs: pd.DataFrame, sets: dict[str, pd.DataFrame]) -> str:
    """Return manifest.json: the rows of each file, the flips each swapping set swaps, and the pinned inputs."""
    pins = {
        name: f"{pin.repo}@{pin.revision}/{pin.file}" for name, pin in audit_dpo.config.INPUTS.items() if name in INPUTS
    }
    swapped = {f"{m}_swapped": int((kept(pairs, m) & pairs.flip.eq(1)).sum()) for m in audit_dpo.config.SWAPPING}
    summary = {"rows": {name: len(s) for name, s in sets.items()}} | swapped
    return json.dumps(summary | {"inputs": pins}, indent=1, ensure_ascii=False) + "\n"


def training_files() -> dict[str, bytes]:
    """Return every file in gpu/ by its path there, without Python caches or hidden files such as .DS_Store."""
    paths = (
        p
        for p in config.GPU.rglob("*")
        if p.is_file()
        and p.suffix != ".pyc"
        and not any(part.startswith((".", "__pycache__")) for part in p.relative_to(config.GPU).parts)
    )
    return {p.relative_to(config.GPU).as_posix(): p.read_bytes() for p in paths}


def pack(files: dict[str, bytes]) -> bytes:
    """Return a tar of ``{path in the bundle: bytes}``, sorted, with fixed times and owners: a rebuild is identical."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for name in sorted(files):
            info = tarfile.TarInfo(f"training_bundle/{name}")
            info.size, info.mtime, info.mode = len(files[name]), 0, 0o755 if name.endswith(".sh") else 0o644
            tar.addfile(info, io.BytesIO(files[name]))
    return buffer.getvalue()


def built() -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Return the ranked pairs and every set built from them, each method's and the validation set, checked."""
    pairs = ranked_pairs()
    sets = {method: training_set(pairs, method) for method in audit_dpo.config.TRAINING_SETS} | {
        "validation": validation_set()
    }
    check(pairs, sets)
    return pairs, sets


def files() -> dict[str, bytes]:
    """Return the published files by name: each method's training set, the validation set and the manifest."""
    pairs, sets = built()
    out = {f"{name}.parquet": huggingface.parquet(s) for name, s in sets.items()}
    return out | {"manifest.json": manifest(pairs, sets).encode("utf-8")}


def dataset_pointer() -> bytes:
    """Return dataset.json: the training sets' repo and revision, each model's methods, and the published replies."""
    pin, replies = audit_dpo.config.INPUTS["training_sets"], audit_dpo.config.REVISIONS["eval"]
    sets = audit_dpo.config.TRAINING_SETS
    methods = {model: [arm for arm in arms if arm in sets] for model, arms in audit_dpo.config.MODEL_ARMS.items()}
    pointer = {"repo": pin.repo, "revision": pin.revision, "methods": methods}
    pointer["replies"] = {"repo": replies.repo, "revision": replies.revision}  # what generate.py's extending runs keep
    return (json.dumps(pointer, indent=1) + "\n").encode("utf-8")


def check_pinned() -> None:
    """Stop unless the pinned training-sets revision holds every set, so the host can load each one it is given."""
    rows = json.loads(audit_dpo.config.INPUTS["training_sets"].path.read_text(encoding="utf-8"))["rows"]
    if missing := [name for name in audit_dpo.config.TRAINING_SETS if name not in rows]:
        sys.exit(f"bundle: the pinned training sets lack {missing}: make train-publish, pin its commit, make data")


def main() -> None:
    """Pack gpu/ and dataset.json into runs/training_bundle.tar, and keep a local copy of the training sets."""
    check_pinned()
    pointer = dataset_pointer()
    config.DATA.mkdir(parents=True, exist_ok=True)
    for name, content in files().items():
        (config.DATA / name).write_bytes(content)
    config.BUNDLE.write_bytes(pack(training_files() | {"dataset.json": pointer}))
    logger.info(
        "%s: copy it to the GPU host once and unpack it there; local training sets in %s", config.BUNDLE, config.DATA
    )


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
