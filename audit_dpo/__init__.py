"""The study's code: the shared modules at the root and one subpackage per step."""

import os

# MLflow, which the dashboards use, reports usage when imported unless this is set.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
