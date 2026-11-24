"""The slice names and the seed are written only in audit_dpo/config.py; every other file imports them."""

import ast

from test_code_size import python_files

from audit_dpo import config

NAMES = {config.E20, config.H50, config.MID}


def literals(path):
    """Return the line and value of every string literal in a file that is a slice name or holds the seed."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    strings = (n for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str))
    return [(n.lineno, n.value) for n in strings if n.value in NAMES or config.SEED in n.value]


def test_slice_names_and_the_seed_are_written_only_in_config():
    skipped = {config.REPO_ROOT / "audit_dpo" / "config.py"}
    files = [p for p in python_files() if p not in skipped and "tests" not in p.relative_to(config.REPO_ROOT).parts]
    found = {str(p.relative_to(config.REPO_ROOT)): hits for p in files if (hits := literals(p))}
    assert len(files) > 15 and not found, f"import these from audit_dpo.config instead: {found}"


def test_the_check_finds_a_literal(tmp_path):
    path = tmp_path / "x.py"
    path.write_text(f'A = "{config.H50}"\nB = f"{{a}}-{config.SEED}"\nC = "{config.H50}_start"\n')
    assert literals(path) == [(1, config.H50), (2, f"-{config.SEED}")]
