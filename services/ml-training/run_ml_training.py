from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.runtime_config import (
    get_runtime_config,
    ensure_artifact_directories,
)

from src.data_utils import load_split

from src.models.baseline_11 import train_baseline
from src.models.random_forest_12 import train_random_forest
from src.models.deep_learning_13 import train_deep_learning
from src.evaluation.evaluate_14 import evaluate_models
from src.models.tuning_15 import tune_random_forest
from src.experiments.mlflow_tracking_16 import track_experiments
from src.export.export_onnx_17 import export_random_forest_onnx
from src.benchmarking.benchmark_onnx_18 import benchmark_onnx

# ============================================================
# STAGE DEFINITIONS
# ============================================================

STAGES = {
    11: "Baseline Logistic Regression",
    12: "Random Forest",
    13: "Deep Learning",
    14: "Model Evaluation",
    15: "Hyperparameter Tuning",
    16: "MLflow Tracking",
    17: "ONNX Export",
    18: "ONNX Benchmarking",
}


# ============================================================
# LOGGING
# ============================================================

CONFIG: dict[str, Any] = {}
LOG_PATH: Path | None = None


def log(message: str, level: str = "INFO", **details) -> None:

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "level": level,
        "message": message,
        **details,
    }

    print(
        f"[{record['timestamp']}] [{level}] {message}",
        flush=True,
    )

    if LOG_PATH is not None:
        with LOG_PATH.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, default=str) + "\n")


# ============================================================
# DATA LOADING
# ============================================================


def load_databricks_split(split_name: str) -> pd.DataFrame:
    """
    Load a Gold Delta table from Databricks.

    Spark data is converted to Pandas only after checking
    the row count to protect driver memory.
    """

    from pyspark.sql import SparkSession

    tables = CONFIG["tables"]

    if split_name not in tables:
        raise ValueError(f"Databricks table configuration missing for: {split_name}")

    table_name = tables[split_name]

    spark = SparkSession.getActiveSession()

    if spark is None:
        spark = SparkSession.builder.getOrCreate()

    log(
        f"Reading Databricks Delta table: {table_name}",
        split=split_name,
    )

    spark_df = spark.table(table_name)

    row_count = spark_df.count()

    max_rows = int(os.getenv("ML_MAX_PANDAS_ROWS", "300000"))

    if row_count > max_rows:
        raise MemoryError(
            f"{split_name} contains {row_count:,} rows. "
            f"Configured Pandas safety limit is {max_rows:,}. "
            "Increase ML_MAX_PANDAS_ROWS only after checking "
            "available driver memory, or use a controlled sample."
        )

    if row_count == 0:
        raise ValueError(f"Databricks table is empty: {table_name}")

    dataframe = spark_df.toPandas()

    target_column = CONFIG["target_column"]

    if target_column not in dataframe.columns:
        raise ValueError(
            f"Target column '{target_column}' missing " f"from table {table_name}"
        )

    log(
        f"Loaded Databricks {split_name} dataset.",
        rows=len(dataframe),
        columns=len(dataframe.columns),
    )

    return dataframe


def load_dataset(split_name: str) -> pd.DataFrame:
    """
    Common data-loading interface.

    Local       -> Parquet
    Databricks  -> Delta tables
    """

    if CONFIG["environment"] == "local":

        dataframe = load_split(split_name)

    elif CONFIG["environment"] == "databricks":

        dataframe = load_databricks_split(split_name)

    else:
        raise ValueError(f"Unsupported environment: {CONFIG['environment']}")

    if dataframe.empty:
        raise ValueError(f"{split_name} dataset is empty.")

    return dataframe


def load_required_datasets(
    selected_stages: list[int],
) -> dict[str, pd.DataFrame]:

    datasets = {}

    needs_training_data = any(stage in selected_stages for stage in [11, 12, 13, 15])

    needs_validation_data = any(
        stage in selected_stages for stage in [11, 12, 13, 14, 15]
    )

    needs_test_data = 18 in selected_stages

    if needs_training_data:
        datasets["train"] = load_dataset("train")

    if needs_validation_data:
        datasets["validation"] = load_dataset("validation")

    if needs_test_data:
        datasets["test"] = load_dataset("test")

    log(
        "Required datasets loaded.",
        datasets={name: dataframe.shape for name, dataframe in datasets.items()},
    )

    return datasets


# ============================================================
# STAGE CONFIGURATION
# ============================================================


def get_stage_config() -> dict[str, Any]:

    return {
        "data_root": CONFIG["data_root"],
        "model_dir": CONFIG["model_dir"],
        "metrics_dir": CONFIG["metrics_dir"],
        "onnx_dir": CONFIG["onnx_dir"],
        "export_dir": CONFIG["onnx_dir"],
        "model_path": CONFIG["model_dir"] / "random_forest.joblib",
        "metrics_path": CONFIG["metrics_dir"] / "random_forest.json",
        "output_path": CONFIG["metrics_dir"] / "evaluation_14.json",
        "tracking_uri": CONFIG["mlflow_tracking_uri"],
        "experiment_name": CONFIG["mlflow_experiment_name"],
        "target_column": CONFIG["target_column"],
        "metadata_path": (CONFIG["onnx_dir"] / "random_forest_metadata.json"),
        "report_path": (CONFIG["metrics_dir"] / "onnx_benchmark_18.json"),
        "model_roots": [
            CONFIG["model_dir"],
            Path("/app/models"),
        ],
    }


# ============================================================
# STAGE EXECUTION
# ============================================================


def execute_stage(
    stage_number: int,
    datasets: dict[str, pd.DataFrame],
    stage_config: dict[str, Any],
) -> None:

    stage_name = STAGES[stage_number]

    log(
        f"Starting ML stage {stage_number}: {stage_name}",
        stage=stage_number,
    )

    train_df = datasets.get("train")
    validation_df = datasets.get("validation")
    test_df = datasets.get("test")

    # --------------------------------------------------------
    # STAGE 11: BASELINE LOGISTIC REGRESSION
    # --------------------------------------------------------

    if stage_number == 11:

        train_baseline(
            config=stage_config,
            train_df=train_df,
            validation_df=validation_df,
        )

    # --------------------------------------------------------
    # STAGE 12: RANDOM FOREST
    # --------------------------------------------------------

    elif stage_number == 12:

        train_random_forest(
            config=stage_config,
            train_df=train_df,
            validation_df=validation_df,
        )

    # --------------------------------------------------------
    # STAGE 13: DEEP LEARNING
    # --------------------------------------------------------

    elif stage_number == 13:

        deep_learning_config = {
            **stage_config,
            "model_path": CONFIG["model_dir"] / "deep_learning.pt",
            "metrics_path": CONFIG["metrics_dir"] / "deep_learning.json",
        }

        train_deep_learning(
            config=deep_learning_config,
            train_df=train_df,
            validation_df=validation_df,
        )

    # --------------------------------------------------------
    # STAGE 14: MODEL EVALUATION
    # --------------------------------------------------------

    elif stage_number == 14:

        evaluate_models(
            config=stage_config,
            validation_df=validation_df,
        )

    # --------------------------------------------------------
    # STAGE 15: HYPERPARAMETER TUNING
    # --------------------------------------------------------

    elif stage_number == 15:

        tune_random_forest(
            config=stage_config,
            train_df=train_df,
            validation_df=validation_df,
        )

    # --------------------------------------------------------
    # STAGE 16: MLFLOW TRACKING
    # --------------------------------------------------------

    elif stage_number == 16:

        track_experiments(
            config=stage_config,
        )

    # --------------------------------------------------------
    # STAGE 17: ONNX EXPORT
    # --------------------------------------------------------

    elif stage_number == 17:

        export_random_forest_onnx(
            config=stage_config,
        )

    # --------------------------------------------------------
    # STAGE 18: ONNX BENCHMARKING
    # --------------------------------------------------------

    elif stage_number == 18:

        benchmark_onnx(
            config=stage_config,
            test_df=test_df,
        )

    else:
        raise ValueError(f"Unsupported stage: {stage_number}")

    log(
        f"Completed ML stage {stage_number}: {stage_name}",
        stage=stage_number,
    )


# ============================================================
# CLI
# ============================================================


def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(description="Vehicle Fault Prediction ML Pipeline")

    parser.add_argument(
        "--stage",
        type=int,
        choices=sorted(STAGES.keys()),
        action="append",
        help="Run selected ML stages. Can be supplied multiple times.",
    )

    parser.add_argument(
        "--skip-dataset-validation",
        action="store_true",
        help="Skip the preliminary dataset target-column check.",
    )

    return parser.parse_args()


# ============================================================
# MAIN
# ============================================================


def main() -> int:

    global CONFIG, LOG_PATH

    args = parse_args()

    try:

        # ------------------------------------------------------------
        # RUNTIME CONFIGURATION
        # ------------------------------------------------------------

        CONFIG = get_runtime_config()

        ensure_artifact_directories(CONFIG)

        run_id = os.getenv(
            "PIPELINE_RUN_ID",
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        )

        # ------------------------------------------------------------
        # PER-RUN ML TRAINING LOG
        # ------------------------------------------------------------

        LOG_PATH = CONFIG["pipeline_runs_dir"] / "ml_training.jsonl"

        LOG_PATH.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        selected_stages = sorted(set(args.stage)) if args.stage else list(STAGES.keys())

        stage_config = get_stage_config()

        log(
            "ML training execution started.",
            environment=CONFIG["environment"],
            selected_stages=selected_stages,
        )

        # ----------------------------------------------------
        # LOAD REQUIRED DATASETS ONCE
        # ----------------------------------------------------

        datasets = load_required_datasets(selected_stages)

        # ----------------------------------------------------
        # PRELIMINARY VALIDATION
        # ----------------------------------------------------

        if not args.skip_dataset_validation:

            for split_name, dataframe in datasets.items():

                target_column = CONFIG["target_column"]

                if target_column not in dataframe.columns:
                    raise ValueError(
                        f"{target_column} missing from {split_name} dataset."
                    )

                if dataframe[target_column].isna().all():
                    raise ValueError(
                        f"{split_name} dataset has no valid target labels."
                    )

        # ----------------------------------------------------
        # EXECUTE SELECTED STAGES
        # ----------------------------------------------------

        completed_stages = []

        for stage_number in selected_stages:

            execute_stage(
                stage_number=stage_number,
                datasets=datasets,
                stage_config=stage_config,
            )

            completed_stages.append(stage_number)

        log(
            "All requested ML stages completed successfully.",
            completed_stages=completed_stages,
        )

        return 0

    except KeyboardInterrupt:

        log(
            "ML training interrupted by user.",
            level="WARNING",
        )

        return 130

    except Exception as exc:

        log(
            "ML training failed.",
            level="ERROR",
            error=str(exc),
        )

        print(
            f"\nML TRAINING FAILED: {exc}",
            file=sys.stderr,
        )

        return 1


if __name__ == "__main__":
    raise SystemExit(main())
