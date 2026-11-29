from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

# ---------------------------------------------------------
# Configuration selection
# ---------------------------------------------------------

SERVICE_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = SERVICE_ROOT / "configs"


def load_runtime_config() -> dict[str, Any]:
    """
    Load local.yaml or databricks.yaml based on ML_ENV.

    ML_ENV defaults to local.
    """

    environment = os.getenv("ML_ENV", "local").strip().lower()

    if environment not in {"local", "databricks"}:
        raise ValueError(
            f"Unsupported ML_ENV='{environment}'. " "Allowed values: local, databricks"
        )

    config_file = CONFIG_DIR / f"{environment}.yaml"

    if not config_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_file}")

    with config_file.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}

    if not isinstance(config, dict):
        raise ValueError(f"Invalid YAML configuration: {config_file}")

    if config.get("environment") != environment:
        raise ValueError(
            f"Environment mismatch in {config_file}. "
            f"Expected '{environment}', got "
            f"'{config.get('environment')}'."
        )

    data_config = config.get("data", {})
    artifact_config = config.get("artifacts", {})
    mlflow_config = config.get("mlflow", {})
    target_config = config.get("target", {})

    # Artifact paths
    artifact_root = Path(artifact_config["root"]).expanduser()
    model_dir = Path(artifact_config["models"]).expanduser()
    metrics_dir = Path(artifact_config["metrics"]).expanduser()
    onnx_dir = Path(artifact_config["onnx"]).expanduser()
    pipeline_runs_dir = Path(artifact_config["pipeline_runs"]).expanduser()

    # Local data uses a Parquet directory.
    # Databricks data is read from Delta tables.
    data_root_value = data_config.get("root")

    data_root = Path(data_root_value).expanduser() if data_root_value else None

    return {
        "environment": environment,
        "data_source": data_config.get("source"),
        "data_root": data_root,
        "catalog": data_config.get("catalog"),
        "schema": data_config.get("schema"),
        "tables": data_config.get("tables", {}),
        "artifact_root": artifact_root,
        "model_dir": model_dir,
        "metrics_dir": metrics_dir,
        "onnx_dir": onnx_dir,
        "pipeline_runs_dir": pipeline_runs_dir,
        "mlflow_tracking_uri": mlflow_config.get("tracking_uri"),
        "mlflow_experiment_name": mlflow_config.get("experiment_name"),
        "target_column": target_config.get("column", "fault_label"),
    }


def get_runtime_config() -> dict[str, Any]:
    """Public function used by pipeline components."""
    return load_runtime_config()


def ensure_artifact_directories(
    config: dict[str, Any] | None = None,
) -> None:
    """Create artifact directories for the selected environment."""

    config = config or get_runtime_config()

    directories = (
        config["artifact_root"],
        config["model_dir"],
        config["metrics_dir"],
        config["onnx_dir"],
        config["pipeline_runs_dir"],
    )

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
