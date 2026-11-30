"""Load a module of audit_dpo/train/gpu/ in tests, as the GPU bundle runs it, without torch."""

import importlib.util
from types import ModuleType

from audit_dpo.train import config


def load_training_module(name: str) -> ModuleType:
    """Import a pure-Python module from audit_dpo/train/gpu/ without adding it to sys.path."""
    path = config.GPU / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_training_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
