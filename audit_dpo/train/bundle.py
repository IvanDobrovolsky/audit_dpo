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
    """Return the 60,679 ranked pairs with the length step's subset columns and the panel's flip (0 outside H50 and E20)."""
    pairs = ultrafeedback.load_ranked_pairs()[["prompt_id", "instruction", "chosen_text", "rejected_text"]]
    path = audit_dpo.config.INPUTS["length_subsets"].path
    subsets = pd.read_csv(path, usecols=["prompt_id", *SUBSET_COLUMNS], dtype={"prompt_id": str})
    flips = pd.read_parquet(audit_dpo.config.INPUTS["panel_pairs"].path, columns=["prompt_id", "flip"])
    table = pairs.merge(subsets, on="prompt_id", how="left", validate="1:1")
    table = table.merge(flips, on="prompt_id", how="left", validate="1:1")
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


def training_set(pairs: pd.DataFrame, method: str) -> pd.DataFrame:
    """Return a method's pairs, sorted by prompt_id; Audit DPO swaps the answers of the panel's flips."""
    column = audit_dpo.config.METHODS[method]
    rows = (pairs if column is None else pairs[pairs[column] == 1]).sort_values("prompt_id")
    swap = (rows.flip == 1) & (method == audit_dpo.config.FLIPPED)
    chosen = rows.rejected_text.where(swap, rows.chosen_text)
    rejected = rows.chosen_text.where(swap, rows.rejected_text)
    return preference_table(rows.prompt_id, rows.instruction, chosen, rejected)


def validation_set() -> pd.DataFrame:
    """Return UF-binarized's test_prefs in its own order, the dev split every method shares."""
    uf = ultrafeedback.read_uf("uf_test")
    return preference_table(uf.prompt_id, uf.instruction, uf.chosen_text, uf.rejected_text)


def check(pairs: pd.DataFrame, sets: dict[str, pd.DataFrame]) -> None:
    """Stop with one line unless every subset column is filled, the full sets have every pair and each half 30,340."""
    if pairs[SUBSET_COLUMNS].isna().any(axis=None):
        sys.exit("bundle: a ranked pair has no row in the length step's subsets; are the pins from the same pairs?")
    n = audit_dpo.config.N_PAIRS
    sizes = {m: len(s) for m, s in sets.items() if m in audit_dpo.config.METHODS}
    expected = {
        m: n if c is None else n - n // 2 for m, c in audit_dpo.config.METHODS.items()
    }  # Easy-50 keeps the easier half
    if sizes != expected:
        sys.exit(f"bundle: training set sizes {sizes} are not {expected}")


def manifest(pairs: pd.DataFrame, sets: dict[str, pd.DataFrame]) -> str:
    """Return manifest.json: the rows of each file, the flips Audit DPO swaps, and the pinned inputs."""
    pins = {
        name: f"{pin.repo}@{pin.revision}/{pin.file}" for name, pin in audit_dpo.config.INPUTS.items() if name in INPUTS
    }
    summary = {"rows": {name: len(s) for name, s in sets.items()}, "audit_dpo_swapped": int(pairs.flip.sum())}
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
    sets = {method: training_set(pairs, method) for method in audit_dpo.config.METHODS} | {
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
    """Return dataset.json: the published repo and revision the host loads, and the method names."""
    pin = audit_dpo.config.INPUTS["training_sets"]
    pointer = {"repo": pin.repo, "revision": pin.revision, "methods": list(audit_dpo.config.METHODS)}
    return (json.dumps(pointer, indent=1) + "\n").encode("utf-8")


def main() -> None:
    """Pack gpu/ and dataset.json into runs/training_bundle.tar, and keep a local copy of the training sets."""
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
