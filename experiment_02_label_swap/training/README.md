# Experiment 2 training bundle

Everything the GPU host needs, unpacked from `training_bundle.tar`. It needs no repository and no API key.

<details open>
<summary>Files</summary>

- `dataset.json`: the Hugging Face repo with the training sets, its pinned revision, and the method names, which are the
  repo's configs: `full_dpo`, `selective_dpo`, `audit_dpo`, `rand50_dpo`, `len50_dpo`, `easylen50_dpo`. Each has a
  `train` split and the shared `validation` split, in TRL's conversational preference format.
- the training code: Python, with its own `requirements.txt`, installed with pip into a venv.

</details>

The code here must not import anything from the repository.
