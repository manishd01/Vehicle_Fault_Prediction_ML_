from __future__ import annotations

import argparse
import json
import math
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
# GLOBAL CONFIGURATION
# ============================================================

CONFIG: dict[str, Any] = {}
LOG_PATH: Path | None = None


# ============================================================
# LOGGING
# ============================================================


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
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

        with LOG_PATH.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, default=str) + "\n")


# ============================================================
# DATABRICKS RUN VALIDATION
# ============================================================


def validate_databricks_run_id(spark_df, expected_run_id: str) -> None:
    """
    Validate the run ID if Stage 06 includes it in the dataset.

    If the column is absent, the run-specific Delta path remains
    the primary protection against reading another run's data.
    """

    possible_columns = [
        "_run_id",
        "pipeline_run_id",
    ]

    run_id_column = next(
        (column for column in possible_columns if column in spark_df.columns),
        None,
    )

    if run_id_column is None:

        log(
            "No pipeline run ID column found in Delta dataset. "
            "Using the run-specific Delta path for isolation.",
            level="WARNING",
        )

        return

    actual_run_ids = [
        str(row[0]) for row in (spark_df.select(run_id_column).distinct().collect())
    ]

    if actual_run_ids != [expected_run_id] and set(actual_run_ids) != {expected_run_id}:

        raise ValueError(
            f"Pipeline run ID mismatch. Expected '{expected_run_id}', "
            f"found {actual_run_ids}."
        )

    log(
        "Delta dataset pipeline run ID validated.",
        pipeline_run_id=expected_run_id,
    )


# ============================================================
# STRATIFIED SPARK SAMPLING
# ============================================================


def stratified_spark_sample(
    spark_df,
    target_column: str,
    max_rows: int,
    seed: int = 42,
):
    """
    Create a stratified sample in Spark before converting to Pandas.

    The sample:
    - Preserves the target classes.
    - Uses deterministic random ordering.
    - Does not collect the complete dataset to the driver.
    - Limits the resulting dataset to max_rows.
    """

    from pyspark.sql import Window
    from pyspark.sql import functions as F

    if max_rows <= 0:
        raise ValueError("ML_MAX_PANDAS_ROWS must be greater than zero.")

    class_counts = spark_df.groupBy(target_column).count().collect()

    if not class_counts:
        raise ValueError("Cannot sample an empty training dataset.")

    if any(row[target_column] is None for row in class_counts):
        raise ValueError(f"Target column '{target_column}' contains null class labels.")

    total_rows = sum(row["count"] for row in class_counts)
    number_of_classes = len(class_counts)

    if total_rows <= max_rows:
        return spark_df

    if max_rows < number_of_classes:
        raise ValueError(
            f"Sampling limit {max_rows} is smaller than the number "
            f"of target classes {number_of_classes}."
        )

    log(
        "Training dataset exceeds Pandas safety limit. "
        "Applying stratified Spark sampling.",
        original_rows=total_rows,
        maximum_rows=max_rows,
        class_distribution={
            str(row[target_column]): row["count"] for row in class_counts
        },
    )

    # Allocate at least one row to every class.
    # Remaining rows are distributed proportionally.
    quotas = {}

    for row in class_counts:
        class_value = row[target_column]
        class_count = row["count"]

        quotas[class_value] = max(
            1,
            math.floor(max_rows * class_count / total_rows),
        )

    # Correct any over-allocation.
    while sum(quotas.values()) > max_rows:

        candidates = [value for value in quotas if quotas[value] > 1]

        if not candidates:
            raise ValueError("Unable to allocate stratified sampling quotas.")

        largest_class = max(
            candidates,
            key=lambda value: quotas[value],
        )

        quotas[largest_class] -= 1

    # Distribute remaining rows using largest fractional remainders.
    remaining = max_rows - sum(quotas.values())

    if remaining > 0:

        remainders = []

        for row in class_counts:

            class_value = row[target_column]
            ideal_quota = max_rows * row["count"] / total_rows

            remainders.append(
                (
                    ideal_quota - math.floor(ideal_quota),
                    class_value,
                )
            )

        remainders.sort(
            key=lambda item: item[0],
            reverse=True,
        )

        for _, class_value in remainders:

            if remaining == 0:
                break

            if quotas[class_value] < next(
                row["count"]
                for row in class_counts
                if row[target_column] == class_value
            ):
                quotas[class_value] += 1
                remaining -= 1

    # Create a small quota DataFrame containing one row per class.
    quota_rows = [(class_value, quota) for class_value, quota in quotas.items()]

    quota_df = spark_df.sparkSession.createDataFrame(
        quota_rows,
        schema=[target_column, "_sample_quota"],
    )

    # Randomly rank rows inside each target class.
    window = Window.partitionBy(target_column).orderBy(F.rand(seed))

    sampled_df = (
        spark_df.withColumn(
            "_sample_row_number",
            F.row_number().over(window),
        )
        .join(
            quota_df,
            on=target_column,
            how="inner",
        )
        .filter(F.col("_sample_row_number") <= F.col("_sample_quota"))
        .drop(
            "_sample_row_number",
            "_sample_quota",
        )
    )

    sampled_count = sampled_df.count()

    if sampled_count > max_rows:
        raise RuntimeError(
            f"Stratified sampling returned {sampled_count:,} rows, "
            f"exceeding the limit of {max_rows:,}."
        )

    log(
        "Stratified Spark sampling completed.",
        original_rows=total_rows,
        sampled_rows=sampled_count,
        class_quotas={str(key): value for key, value in quotas.items()},
    )

    return sampled_df


# ============================================================
# DATA LOADING
# ============================================================


def load_databricks_split(split_name: str) -> pd.DataFrame:
    """
    Databricks:
    Read the run-specific Delta dataset produced by Stage 06.

    Training data is sampled in Spark when it exceeds the
    Pandas safety limit. Validation and test data are not sampled.
    """

    from pyspark.sql import SparkSession

    split_paths = CONFIG.get("split_paths", {})

    if split_name not in split_paths:
        raise ValueError(f"Databricks Delta path missing for split: {split_name}")

    delta_path = split_paths[split_name]

    spark = SparkSession.getActiveSession()

    if spark is None:
        spark = SparkSession.builder.getOrCreate()

    log(
        f"Reading Databricks Delta dataset: {delta_path}",
        split=split_name,
        pipeline_run_id=CONFIG.get("pipeline_run_id"),
    )

    spark_df = spark.read.format("delta").load(str(delta_path))

    target_column = CONFIG["target_column"]

    if target_column not in spark_df.columns:
        raise ValueError(
            f"Target column '{target_column}' missing from "
            f"Delta dataset: {delta_path}"
        )

    row_count = spark_df.count()

    if row_count == 0:
        raise ValueError(f"Databricks Delta dataset is empty: {delta_path}")

    # Check that the data belongs to this pipeline run,
    # whenever the dataset carries a run ID column.
    validate_databricks_run_id(
        spark_df,
        CONFIG["pipeline_run_id"],
    )

    max_rows = int(os.getenv("ML_MAX_PANDAS_ROWS", "300000"))

    # Only training data can be sampled.
    if split_name == "train" and row_count > max_rows:

        spark_df = stratified_spark_sample(
            spark_df=spark_df,
            target_column=target_column,
            max_rows=max_rows,
            seed=42,
        )

    # Validation and test must remain complete.
    elif row_count > max_rows:

        raise MemoryError(
            f"{split_name} contains {row_count:,} rows. "
            f"Pandas safety limit is {max_rows:,}. "
            "Validation and test datasets are not automatically sampled. "
            "Increase ML_MAX_PANDAS_ROWS only after checking "
            "available Databricks driver memory."
        )

    dataframe = spark_df.toPandas()

    if dataframe.empty:
        raise ValueError(f"Loaded Databricks {split_name} dataset is empty.")

    log(
        f"Loaded Databricks {split_name} dataset successfully.",
        rows=len(dataframe),
        columns=len(dataframe.columns),
    )

    return dataframe


def load_dataset(split_name: str) -> pd.DataFrame:
    """
    Common data-loading interface.

    Local       -> Parquet
    Databricks  -> Delta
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

    model_roots = [CONFIG["model_dir"]]

    # Preserve the existing local Docker model fallback.
    if CONFIG["environment"] == "local":
        model_roots.append(Path("/app/models"))

    return {
        "data_root": CONFIG["data_root"],
        "model_dir": CONFIG["model_dir"],
        "metrics_dir": CONFIG["metrics_dir"],
        "onnx_dir": CONFIG["onnx_dir"],
        "export_dir": CONFIG["onnx_dir"],
        "model_path": (CONFIG["model_dir"] / "random_forest.joblib"),
        "metrics_path": (CONFIG["metrics_dir"] / "random_forest.json"),
        "output_path": (CONFIG["metrics_dir"] / "evaluation_14.json"),
        "tracking_uri": CONFIG["mlflow_tracking_uri"],
        "experiment_name": CONFIG["mlflow_experiment_name"],
        "target_column": CONFIG["target_column"],
        "metadata_path": (CONFIG["onnx_dir"] / "random_forest_metadata.json"),
        "report_path": (CONFIG["metrics_dir"] / "onnx_benchmark_18.json"),
        "model_roots": model_roots,
        "pipeline_run_id": CONFIG.get("pipeline_run_id"),
        "run_dir": CONFIG.get("run_dir"),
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

    # STAGE 11: BASELINE LOGISTIC REGRESSION
    if stage_number == 11:

        train_baseline(
            config=stage_config,
            train_df=train_df,
            validation_df=validation_df,
        )

    # STAGE 12: RANDOM FOREST
    elif stage_number == 12:

        train_random_forest(
            config=stage_config,
            train_df=train_df,
            validation_df=validation_df,
        )

    # STAGE 13: DEEP LEARNING
    elif stage_number == 13:

        deep_learning_config = {
            **stage_config,
            "model_path": (CONFIG["model_dir"] / "deep_learning.pt"),
            "metrics_path": (CONFIG["metrics_dir"] / "deep_learning.json"),
        }

        train_deep_learning(
            config=deep_learning_config,
            train_df=train_df,
            validation_df=validation_df,
        )

    # STAGE 14: MODEL EVALUATION
    elif stage_number == 14:

        evaluate_models(
            config=stage_config,
            validation_df=validation_df,
        )

    # STAGE 15: HYPERPARAMETER TUNING
    elif stage_number == 15:

        tune_random_forest(
            config=stage_config,
            train_df=train_df,
            validation_df=validation_df,
        )

    # STAGE 16: MLFLOW TRACKING
    elif stage_number == 16:

        track_experiments(
            config=stage_config,
        )

    # STAGE 17: ONNX EXPORT
    elif stage_number == 17:

        export_random_forest_onnx(
            config=stage_config,
        )

    # STAGE 18: ONNX BENCHMARKING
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
        "--environment",
        type=str,
        choices=["local", "databricks"],
        default=None,
        help="Execution environment. Defaults to ML_ENV or local config.",
    )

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
        help="Skip preliminary dataset target-column validation.",
    )

    parser.add_argument(
        "--pipeline-run-id",
        type=str,
        default=None,
        help="Pipeline run ID supplied by the master pipeline.",
    )

    return parser.parse_args()


# ============================================================
# MAIN
# ============================================================


def main() -> int:

    global CONFIG, LOG_PATH

    args = parse_args()

    try:

        # ----------------------------------------------------
        # ENVIRONMENT
        # ----------------------------------------------------

        if args.environment:
            os.environ["ML_ENV"] = args.environment

        # ----------------------------------------------------
        # PIPELINE RUN ID
        # ----------------------------------------------------

        if args.pipeline_run_id:
            os.environ["PIPELINE_RUN_ID"] = args.pipeline_run_id

        # ----------------------------------------------------
        # LOAD RUNTIME CONFIGURATION
        # ----------------------------------------------------

        CONFIG = get_runtime_config()

        environment = CONFIG["environment"]

        if environment not in ["local", "databricks"]:
            raise ValueError(f"Unsupported environment: {environment}")

        # ----------------------------------------------------
        # ENVIRONMENT-SPECIFIC VALIDATION
        # ----------------------------------------------------

        if environment == "local":

            if CONFIG["data_source"] != "parquet":
                raise ValueError("Local ML execution requires Parquet data.")

        elif environment == "databricks":

            expected_run_id = os.getenv("PIPELINE_RUN_ID")

            if not expected_run_id:
                raise ValueError("PIPELINE_RUN_ID is required in Databricks mode.")

            if CONFIG["pipeline_run_id"] != expected_run_id:
                raise ValueError(
                    "Pipeline run ID mismatch between runtime "
                    "configuration and environment."
                )

            if CONFIG["data_source"] != "delta":
                raise ValueError(
                    "Databricks ML execution requires direct Delta loading."
                )

        # ----------------------------------------------------
        # CREATE RUN-SPECIFIC ARTIFACT DIRECTORIES
        # ----------------------------------------------------

        ensure_artifact_directories(CONFIG)

        # ----------------------------------------------------
        # LOG FILE
        # ----------------------------------------------------

        if environment == "local":

            LOG_PATH = CONFIG["pipeline_runs_dir"] / "ml_training.jsonl"

            LOG_PATH.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

        else:

            # Databricks captures stdout in the task output.
            # Avoid append operations on the Unity Catalog Volume.
            LOG_PATH = None

        # ----------------------------------------------------
        # SELECT STAGES
        # ----------------------------------------------------

        selected_stages = sorted(set(args.stage)) if args.stage else list(STAGES.keys())

        stage_config = get_stage_config()

        log(
            "ML training execution started.",
            environment=environment,
            pipeline_run_id=CONFIG.get("pipeline_run_id"),
            selected_stages=selected_stages,
            run_dir=str(CONFIG["run_dir"]),
        )

        # ----------------------------------------------------
        # LOAD REQUIRED DATASETS
        # ----------------------------------------------------

        datasets = load_required_datasets(selected_stages)

        # ----------------------------------------------------
        # PRELIMINARY DATA VALIDATION
        # ----------------------------------------------------

        if not args.skip_dataset_validation:

            target_column = CONFIG["target_column"]

            for split_name, dataframe in datasets.items():

                if target_column not in dataframe.columns:
                    raise ValueError(
                        f"Target column '{target_column}' "
                        f"missing from {split_name} dataset."
                    )

                if dataframe[target_column].isna().all():
                    raise ValueError(
                        f"{split_name} dataset has no valid target labels."
                    )

        # ----------------------------------------------------
        # EXECUTE SELECTED ML STAGES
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
            "ML training interrupted.",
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


# if __name__ == "__main__":
#     raise SystemExit(main())


# ============================================================
# SCRIPT ENTRY POINT
# ============================================================

if __name__ == "__main__":

    exit_code = main()

    # Successful execution: return normally.
    if exit_code == 0:
        print(
            "\nML TRAINING SCRIPT FINISHED SUCCESSFULLY.",
            flush=True,
        )

    # Failed execution: raise a real exception so that
    # Databricks and other orchestrators detect the failure.
    else:
        raise RuntimeError(f"ML training pipeline failed with exit code: {exit_code}")
