"""A step imports only audit_dpo's root and earlier steps; in the root, only reproduce.py and pipeline.py import steps."""

import ast

from test_code_size import python_files

from audit_dpo import config

STEPS = ["panel", "length", "train", "eval", "analysis", "figures"]  # the order the data flows


def steps_imported(source: str) -> set[str]:
    """Return the steps a file imports from."""
    nodes = list(ast.walk(ast.parse(source)))
    names = [a.name for n in nodes if isinstance(n, ast.Import) for a in n.names]
    names += [n.module for n in nodes if isinstance(n, ast.ImportFrom) and n.module]
    return {name.split(".")[1] for name in names if name.startswith("audit_dpo.") and name.split(".")[1] in STEPS}


def test_a_step_imports_only_earlier_steps_and_the_root_imports_none():
    wrong = {}
    for path in python_files():
        parts = path.relative_to(config.REPO_ROOT).parts
        if parts[0] != "audit_dpo" or "gpu" in parts or parts[1:] in (("reproduce.py",), ("pipeline.py",)):
            continue
        allowed = set(STEPS[: STEPS.index(parts[1]) + 1]) if len(parts) > 2 else set()
        if later := steps_imported(path.read_text(encoding="utf-8")) - allowed:
            wrong["/".join(parts)] = sorted(later)
    assert not wrong, f"these files import a later step: {wrong}"


def test_the_check_finds_an_import_from_a_step():
    source = "import audit_dpo.config\nfrom audit_dpo.eval import jobs\nimport audit_dpo.train.config\nfrom audit_dpo import log\n"
    assert steps_imported(source) == {"eval", "train"}
