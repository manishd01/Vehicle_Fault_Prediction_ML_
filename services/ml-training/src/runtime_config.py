from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

SERVICE_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = SERVICE_ROOT / "configs"


def load_runtime_config() -> dict[str, Any]:

    environment = os.getenv("ML_ENV", "local").strip().lower()

    if environment not in {"local", "databricks"}:
        raise ValueError(
            f"Unsupported ML_ENV: {environment}. " "Expected 'local' or 'databricks'."
        )

    config_file = CONFIG_DIR / f"{environment}.yaml"

    if not config_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_file}")

    with config_file.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}

    data_config = config.get("data", {})
    artifact_config = config.get("artifacts", {})
    mlflow_config = config.get("mlflow", {})
    target_config = config.get("target", {})

    # ========================================================
    # LOCAL CONFIGURATION
    # ========================================================

    artifact_root = Path(artifact_config["root"]).expanduser()

    model_dir = Path(artifact_config["models"]).expanduser()
    metrics_dir = Path(artifact_config["metrics"]).expanduser()
    onnx_dir = Path(artifact_config["onnx"]).expanduser()
    pipeline_runs_dir = Path(artifact_config["pipeline_runs"]).expanduser()

    data_root_value = data_config.get("root")

    data_root = Path(data_root_value).expanduser() if data_root_value else None

    run_dir = None
    split_paths = {}

    # ========================================================
    # DATABRICKS CONFIGURATION
    # ========================================================

    if environment == "databricks":

        pipeline_run_id = os.getenv("PIPELINE_RUN_ID", "").strip()

        if not pipeline_run_id:
            raise ValueError("PIPELINE_RUN_ID is required for Databricks ML training.")

        if not re.fullmatch(r"[A-Za-z0-9_-]+", pipeline_run_id):
            raise ValueError(f"Invalid PIPELINE_RUN_ID: {pipeline_run_id}")

        # Root directory containing individual pipeline runs.
        runs_root = Path(artifact_config["root"]).expanduser()

        # Every run receives its own isolated folder.
        run_dir = runs_root / pipeline_run_id

        artifact_root = run_dir

        model_dir = run_dir / artifact_config["models"]
        metrics_dir = run_dir / artifact_config["metrics"]
        onnx_dir = run_dir / artifact_config["onnx"]

        pipeline_runs_dir = run_dir / artifact_config["pipeline_runs"]

        data_root = run_dir / "data"

        # Resolve the three run-specific Delta dataset paths.
        for split_name, relative_path in data_config.get("splits", {}).items():

            relative_path = Path(relative_path)

            if relative_path.is_absolute() or ".." in relative_path.parts:
                raise ValueError(
                    f"Invalid relative path for {split_name}: " f"{relative_path}"
                )

            split_paths[split_name] = run_dir / relative_path

        required_splits = {"train", "validation", "test"}

        missing_splits = required_splits - set(split_paths)

        if missing_splits:
            raise ValueError(
                f"Missing Databricks split paths: {sorted(missing_splits)}"
            )

    # ========================================================
    # OPTIONAL EXTERNAL RUN DIRECTORY OVERRIDE
    # ========================================================

    run_dir_override = os.getenv("PIPELINE_RUN_DIR")

    if environment == "local" and run_dir_override:

        run_dir = Path(run_dir_override).expanduser()

        artifact_root = run_dir
        data_root = run_dir / "data"
        model_dir = run_dir / "models"
        metrics_dir = run_dir / "metrics"
        onnx_dir = model_dir / "onnx"
        pipeline_runs_dir = run_dir / "logs"

    # ========================================================
    # FINAL CONFIGURATION
    # ========================================================

    return {
        "environment": environment,
        "pipeline_run_id": os.getenv("PIPELINE_RUN_ID"),
        "run_dir": run_dir,
        "data_source": data_config.get("source"),
        "data_root": data_root,
        "split_paths": split_paths,
        "catalog": data_config.get("catalog"),
        "schema": data_config.get("schema"),
        "volume": data_config.get("volume"),
        "artifact_root": artifact_root,
        "model_dir": model_dir,
        "metrics_dir": metrics_dir,
        "onnx_dir": onnx_dir,
        "pipeline_runs_dir": pipeline_runs_dir,
        "mlflow_tracking_uri": mlflow_config.get("tracking_uri"),
        "mlflow_experiment_name": mlflow_config.get("experiment_name"),
        "target_column": target_config.get(
            "column",
            "fault_label",
        ),
    }


def get_runtime_config() -> dict[str, Any]:
    return load_runtime_config()


def ensure_artifact_directories(
    config: dict[str, Any] | None = None,
) -> None:

    config = config or get_runtime_config()

    directories = (
        config["artifact_root"],
        config["model_dir"],
        config["metrics_dir"],
        config["onnx_dir"],
        config["pipeline_runs_dir"],
    )

    if config.get("data_root") is not None:
        directories += (config["data_root"],)

    for directory in directories:
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )
