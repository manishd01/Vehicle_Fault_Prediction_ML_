from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# load_dotenv()
load_dotenv(Path(__file__).resolve().parent / ".env")

# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / "data"
RUNS_ROOT = DATA_ROOT / "pipeline_runs"

PYSPARK_SERVICE = "pyspark"
ML_SERVICE = "ml-training"

DEFAULT_INPUT = DATA_ROOT / "raw" / "MetroPT3(AirCompressor).csv"

LOCAL_JOBS = [
    (1, "01_ingest.py", "Raw CSV ingestion"),
    (2, "02_inspect_parquet.py", "Parquet inspection"),
    (3, "03_validate_data.py", "Data validation"),
    (4, "04_data_quality.py", "Data quality checks"),
    (5, "05_time_series_analysis.py", "Time-series analysis"),
    (6, "06_time_series_preparation.py", "Time-series preparation"),
    (7, "07_target_creation.py", "Fault target creation"),
    (8, "08_feature_engineering.py", "Feature engineering"),
    (9, "09_feature_analysis.py", "Feature analysis"),
    (10, "10_train_val_test_split.py", "Train/validation/test split"),
]

ML_STAGES = [
    (11, "Baseline model", "src/models/baseline_11.py"),
    (12, "Random Forest model", "src/models/random_forest_12.py"),
    (13, "Deep learning model", "src/models/deep_learning_13.py"),
    (14, "Model evaluation", "src/evaluation/evaluate_14.py"),
    (15, "Hyperparameter tuning", "src/models/tuning_15.py"),
    (16, "MLflow tracking", "src/experiments/mlflow_tracking_16.py"),
    (17, "ONNX export", "src/export/export_onnx_17.py"),
    (18, "ONNX benchmarking", "src/benchmarking/benchmark_onnx_18.py"),
]

DATABRICKS_NOTEBOOKS = [
    (1, "01_bronze_ingestion"),
    (2, "02_silver_quality"),
    (3, "03_silver_timeseries"),
    (4, "04_gold_labels"),
    (5, "05_gold_features"),
    (6, "06_gold_dataset"),
]

DATASET_SPLITS = ["train", "validation", "test"]


# ============================================================
# 2. COMMON HELPERS
# ============================================================


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def create_run_id(mode: str) -> str:
    prefix = "LOCAL" if mode == "local" else "DATABRICKS"
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return f"{prefix}_{timestamp}"


def validate_run_id(mode: str, run_id: str) -> None:
    expected_prefix = "LOCAL_" if mode == "local" else "DATABRICKS_"

    pattern = re.escape(expected_prefix) + r"[A-Za-z0-9][A-Za-z0-9._-]*"

    if not re.fullmatch(pattern, run_id):
        raise ValueError(
            f"Invalid Run ID: {run_id}. "
            f"Expected a safe ID beginning with {expected_prefix}"
        )


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_suffix(path.suffix + ".tmp")

    temporary_path.write_text(
        json.dumps(data, indent=4, default=str),
        encoding="utf-8",
    )

    temporary_path.replace(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def validate_input_path(path: Path) -> Path:
    path = path.expanduser().resolve()

    if not path.exists():
        raise FileNotFoundError(f"Input CSV does not exist: {path}")

    if not path.is_file():
        raise ValueError(f"Input path is not a file: {path}")

    if path.suffix.lower() != ".csv":
        raise ValueError("The local ingestion job currently expects a CSV file.")

    try:
        path.relative_to(DATA_ROOT.resolve())
    except ValueError as exc:
        raise ValueError(
            "The input CSV must be inside the project's data directory.\n"
            f"Expected inside: {DATA_ROOT}\n"
            f"Provided: {path}"
        ) from exc

    return path


def container_data_path(host_path: Path) -> str:
    relative_path = host_path.resolve().relative_to(DATA_ROOT.resolve())
    return f"/app/data/{relative_path.as_posix()}"


def get_run_container_path(pipeline: Pipeline) -> str:
    return f"/app/data/pipeline_runs/" f"{pipeline.mode}/{pipeline.run_id}"


# ============================================================
# 3. CHECKPOINT, LOG AND REPORT MANAGEMENT
# ============================================================


class Pipeline:

    def __init__(
        self,
        mode: str,
        run_id: str,
        run_dir: Path,
        checkpoint: dict[str, Any],
    ):
        self.mode = mode
        self.run_id = run_id
        self.run_dir = run_dir
        self.checkpoint = checkpoint

        # Ensure the run directory exists before creating children.
        self.run_dir.mkdir(parents=True, exist_ok=True)

        # Standard directory structure for every run.
        directories = [
            self.run_dir / "data" / "processed",
            self.run_dir / "models" / "onnx",
            self.run_dir / "metrics",
            self.run_dir / "logs",
        ]

        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)

        # Run-level files.
        self.checkpoint_path = self.run_dir / "checkpoint.json"
        self.log_path = self.run_dir / "logs" / "pipeline.log"
        self.report_path = self.run_dir / "run_report.json"

        self.log_path.touch(exist_ok=True)

        self.save_checkpoint()
        self.save_report()

    def log(
        self,
        level: str,
        message: str,
        **details: Any,
    ) -> None:

        record = {
            "timestamp": utc_now(),
            "run_id": self.run_id,
            "mode": self.mode,
            "level": level,
            "message": message,
            **details,
        }

        print(
            f"[{record['timestamp']}] [{level}] {message}",
            flush=True,
        )

        with self.log_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, default=str) + "\n")

    def save_checkpoint(self) -> None:
        self.checkpoint["updated_at"] = utc_now()
        atomic_write_json(self.checkpoint_path, self.checkpoint)

    def save_report(self, error: str | None = None) -> None:
        stages = self.checkpoint.get("stages", {})

        counts = {
            "completed": 0,
            "failed": 0,
            "running": 0,
            "pending": 0,
        }

        for stage in stages.values():
            status = stage.get("status", "PENDING").lower()

            if status in counts:
                counts[status] += 1

        report = {
            "run_id": self.run_id,
            "mode": self.mode,
            "status": self.checkpoint.get("status"),
            "created_at": self.checkpoint.get("created_at"),
            "updated_at": utc_now(),
            "completed_at": self.checkpoint.get("completed_at"),
            "failed_at": self.checkpoint.get("failed_at"),
            "input_path": self.checkpoint.get("input_path"),
            "input_fingerprint": self.checkpoint.get("input_fingerprint"),
            "stage_summary": counts,
            "stages": stages,
            "error": error or self.checkpoint.get("error"),
        }

        atomic_write_json(self.report_path, report)

    def stage_status(
        self,
        stage: int,
        status: str,
        **details: Any,
    ) -> None:

        key = str(stage)

        self.checkpoint.setdefault("stages", {})
        previous = self.checkpoint["stages"].get(key, {})

        if status in {"RUNNING", "COMPLETED"}:
            previous.pop("error", None)

        self.checkpoint["stages"][key] = {
            **previous,
            "status": status,
            "updated_at": utc_now(),
            **details,
        }

        self.save_checkpoint()
        self.save_report()

    def stage_completed(self, stage: int) -> bool:
        return (
            self.checkpoint.get("stages", {}).get(str(stage), {}).get("status")
            == "COMPLETED"
        )

    def first_incomplete_stage(
        self,
        stages: list[int],
    ) -> int | None:

        for stage in stages:
            if not self.stage_completed(stage):
                return stage

        return None


# ============================================================
# 4. RUN CREATION AND RESUME
# ============================================================


def create_checkpoint(
    mode: str,
    run_id: str,
    fingerprint: str | None,
    input_path: Path | None,
    input_container_path: str | None,
) -> dict[str, Any]:

    return {
        "run_id": run_id,
        "mode": mode,
        "status": "RUNNING",
        "created_at": utc_now(),
        "updated_at": utc_now(),
        "input_path": str(input_path) if input_path else None,
        "input_fingerprint": fingerprint,
        "input_container_path": input_container_path,
        "stages": {},
        "databricks_run_id": None,
        "error": None,
    }


def create_new_run(
    mode: str,
    fingerprint: str | None,
    input_path: Path | None,
    input_container_path: str | None,
    requested_run_id: str | None,
) -> tuple[str, Path, dict[str, Any]]:

    mode_root = RUNS_ROOT / mode
    mode_root.mkdir(parents=True, exist_ok=True)

    run_id = requested_run_id or create_run_id(mode)

    validate_run_id(mode, run_id)

    run_dir = mode_root / run_id

    # Never overwrite an existing run.
    if run_dir.exists():
        raise FileExistsError(
            f"Run folder already exists: {run_dir}\n"
            "Use --resume with this run ID to continue it."
        )

    run_dir.mkdir(parents=True, exist_ok=False)

    checkpoint = create_checkpoint(
        mode,
        run_id,
        fingerprint,
        input_path,
        input_container_path,
    )

    return run_id, run_dir, checkpoint


def find_latest_run(mode: str) -> tuple[str, Path]:
    mode_root = RUNS_ROOT / mode

    if not mode_root.exists():
        raise FileNotFoundError(f"No runs exist for mode: {mode}")

    candidates = [
        folder
        for folder in mode_root.iterdir()
        if folder.is_dir() and (folder / "checkpoint.json").is_file()
    ]

    if not candidates:
        raise FileNotFoundError(f"No resumable runs found in: {mode_root}")

    latest = max(
        candidates,
        key=lambda folder: folder.stat().st_mtime,
    )

    return latest.name, latest


def load_existing_run(
    mode: str,
    requested_run_id: str,
) -> tuple[str, Path, dict[str, Any]]:

    if requested_run_id.lower() == "latest":
        run_id, run_dir = find_latest_run(mode)
    else:
        run_id = requested_run_id
        run_dir = RUNS_ROOT / mode / run_id

    validate_run_id(mode, run_id)

    checkpoint_path = run_dir / "checkpoint.json"

    if not run_dir.is_dir() or not checkpoint_path.is_file():
        raise FileNotFoundError(f"Run not found or checkpoint missing: {run_dir}")

    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))

    if checkpoint.get("run_id") != run_id:
        raise ValueError("Run ID does not match the saved checkpoint.")

    if checkpoint.get("mode") != mode:
        raise ValueError("Cannot resume a run created in a different mode.")

    if checkpoint.get("status") == "COMPLETED":
        raise ValueError("This run is already completed. Start a new run instead.")

    checkpoint["status"] = "RUNNING"
    checkpoint["error"] = None
    checkpoint["resumed_at"] = utc_now()

    return run_id, run_dir, checkpoint


# ============================================================
# 5. DOCKER COMMAND EXECUTION
# ============================================================


def run_command(
    pipeline: Pipeline,
    command: list[str],
    stage_name: str,
    env: dict[str, str] | None = None,
) -> None:

    pipeline.log(
        "INFO",
        f"Starting: {stage_name}",
        command=command,
    )

    process_env = os.environ.copy()

    if env:
        process_env.update(env)

    process_env["PYTHONIOENCODING"] = "utf-8"

    try:
        result = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            env=process_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )

        output = result.stdout or ""

        if output:
            for line in output.splitlines():
                pipeline.log("INFO", line)

        if result.returncode != 0:
            raise subprocess.CalledProcessError(
                result.returncode,
                command,
            )

        pipeline.log(
            "INFO",
            f"Completed: {stage_name}",
            return_code=result.returncode,
        )

    except Exception as exc:
        pipeline.log(
            "ERROR",
            f"Failed: {stage_name}",
            error=str(exc),
        )
        raise


def run_local_pyspark_job(
    job_file: str,
    pipeline: Pipeline,
) -> None:

    container_run_dir = get_run_container_path(pipeline)
    container_data_root = f"{container_run_dir}/data"
    container_processed_root = f"{container_data_root}/processed"

    environment_args = [
        "-e",
        f"DATA_ROOT={container_data_root}",
        "-e",
        f"PARQUET_PATH={container_processed_root}/metropt",
    ]

    if job_file == "01_ingest.py":
        input_container_path = pipeline.checkpoint.get("input_container_path")

        if not input_container_path:
            raise ValueError("The checkpoint does not contain input_container_path.")

        environment_args.extend(
            [
                "-e",
                f"CSV_PATH={input_container_path}",
            ]
        )

    command = [
        "docker",
        "compose",
        "run",
        "--rm",
        "-T",
        *environment_args,
        PYSPARK_SERVICE,
        "python",
        f"jobs/{job_file}",
    ]

    run_command(pipeline, command, job_file)


def run_local_ml_stage(
    stage: int,
    pipeline: Pipeline,
) -> None:

    # ML training runs in Docker for both modes.
    # Databricks datasets are exported to this run's local directory first.
    container_run_dir = get_run_container_path(pipeline)
    container_data_root = f"{container_run_dir}/data"

    command = [
        "docker",
        "compose",
        "run",
        "--rm",
        "-T",
        "-e",
        f"DATA_ROOT={container_data_root}",
        "-e",
        f"PIPELINE_RUN_DIR={container_run_dir}",
        "-e",
        "ML_ENV=local",
        "-e",
        "PYTHONPATH=/app",
        "-e",
        f"PIPELINE_RUN_ID={pipeline.run_id}",
        "-e",
        "MLFLOW_TRACKING_URI=http://mlflow:5000",
        ML_SERVICE,
        "python",
        "run_ml_training.py",
        "--stage",
        str(stage),
    ]

    run_command(
        pipeline,
        command,
        f"ML stage {stage}",
    )


# ============================================================
# 6. ML DATASET VALIDATION
# ============================================================


def validate_ml_datasets(pipeline: Pipeline) -> None:

    # Both modes use the current run's processed datasets.
    processed_root = pipeline.run_dir / "data" / "processed"

    for split in DATASET_SPLITS:

        split_path = processed_root / split

        if not split_path.exists():
            raise FileNotFoundError(f"Required ML dataset is missing: {split_path}")

        parquet_files = (
            list(split_path.rglob("*.parquet")) if split_path.is_dir() else [split_path]
        )

        if not parquet_files:
            raise FileNotFoundError(
                f"No Parquet files found for '{split}': {split_path}"
            )

    pipeline.log(
        "INFO",
        "All ML input datasets validated.",
        processed_root=str(processed_root),
    )


# ============================================================
# 7. LOCAL PIPELINE STAGES
# ============================================================


def execute_local_data_stages(
    pipeline: Pipeline,
) -> None:

    for stage, job_file, description in LOCAL_JOBS:

        if pipeline.stage_completed(stage):
            pipeline.log(
                "INFO",
                f"Skipping completed stage {stage}: {description}",
            )
            continue

        pipeline.stage_status(
            stage,
            "RUNNING",
            job=job_file,
        )

        pipeline.log(
            "INFO",
            f"Stage {stage}: {description}",
        )

        try:
            run_local_pyspark_job(job_file, pipeline)

            pipeline.stage_status(
                stage,
                "COMPLETED",
                job=job_file,
            )

        except Exception as exc:
            pipeline.stage_status(
                stage,
                "FAILED",
                job=job_file,
                error=str(exc),
            )
            raise


def execute_ml_stages(pipeline: Pipeline) -> None:

    validate_ml_datasets(pipeline)

    for stage, description, script in ML_STAGES:

        if pipeline.stage_completed(stage):
            pipeline.log(
                "INFO",
                f"Skipping completed stage {stage}: {description}",
            )
            continue

        pipeline.stage_status(
            stage,
            "RUNNING",
            script=script,
        )

        pipeline.log(
            "INFO",
            f"Stage {stage}: {description}",
        )

        try:
            run_local_ml_stage(stage, pipeline)

            pipeline.stage_status(
                stage,
                "COMPLETED",
                script=script,
            )

        except Exception as exc:
            pipeline.stage_status(
                stage,
                "FAILED",
                script=script,
                error=str(exc),
            )
            raise


# ============================================================
# 8. DATABRICKS API
# ============================================================


def databricks_request(
    host: str,
    token: str,
    endpoint: str,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:

    url = f"{host.rstrip('/')}/api/2.1/{endpoint}"

    body = None

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }

    if payload is not None:
        body = json.dumps(payload).encode("utf-8")

    request = urllib.request.Request(
        url,
        data=body,
        headers=headers,
        method="POST" if payload is not None else "GET",
    )

    try:
        with urllib.request.urlopen(
            request,
            timeout=60,
        ) as response:

            return json.loads(response.read().decode("utf-8"))

    except urllib.error.HTTPError as exc:
        response_body = exc.read().decode(
            "utf-8",
            errors="replace",
        )

        raise RuntimeError(f"Databricks API error {exc.code}: {response_body}") from exc


def get_databricks_config() -> tuple[str, str, str]:

    host = os.environ.get("DATABRICKS_HOST", "").strip()
    token = os.environ.get("DATABRICKS_TOKEN", "").strip()
    job_id = os.environ.get("DATABRICKS_JOB_ID", "").strip()

    if not host or not token or not job_id:
        raise RuntimeError(
            "Databricks mode requires DATABRICKS_HOST, "
            "DATABRICKS_TOKEN and DATABRICKS_JOB_ID."
        )

    try:
        int(job_id)
    except ValueError as exc:
        raise ValueError("DATABRICKS_JOB_ID must be an integer.") from exc

    return host, token, job_id


def submit_or_repair_databricks_run(
    pipeline: Pipeline,
    host: str,
    token: str,
    job_id: str,
) -> int:

    saved_run_id = pipeline.checkpoint.get("databricks_run_id")

    if not saved_run_id:

        result = databricks_request(
            host,
            token,
            "jobs/run-now",
            {
                "job_id": int(job_id),
                "job_parameters": {
                    "pipeline_run_id": pipeline.run_id,
                },
            },
        )

        saved_run_id = result.get("run_id")

        if not saved_run_id:
            raise RuntimeError(f"Databricks did not return a run ID: {result}")

        pipeline.checkpoint["databricks_run_id"] = saved_run_id
        pipeline.save_checkpoint()

        pipeline.log(
            "INFO",
            "Databricks job submitted.",
            databricks_run_id=saved_run_id,
            pipeline_run_id=pipeline.run_id,
        )

        return int(saved_run_id)

    run_info = databricks_request(
        host,
        token,
        f"jobs/runs/get?run_id={int(saved_run_id)}",
    )

    state = run_info.get("state", {})
    lifecycle = state.get("life_cycle_state")
    result_state = state.get("result_state")

    if lifecycle in {
        "TERMINATED",
        "SKIPPED",
        "INTERNAL_ERROR",
    }:

        if result_state == "SUCCESS":
            pipeline.log(
                "INFO",
                "Existing Databricks run already succeeded.",
                databricks_run_id=saved_run_id,
            )

            return int(saved_run_id)

        tasks = run_info.get("tasks", [])
        failed_tasks = []

        for task in tasks:
            task_state = task.get("state", {})
            task_lifecycle = task_state.get("life_cycle_state")
            task_result = task_state.get("result_state")

            if task_result not in {None, "SUCCESS"} or task_lifecycle in {
                "INTERNAL_ERROR",
                "SKIPPED",
            }:
                failed_tasks.append(task.get("task_key"))

        failed_tasks = [key for key in failed_tasks if key]

        if not failed_tasks:
            raise RuntimeError(
                "The previous Databricks run failed, but its failed "
                "task keys could not be identified. "
                "Check the Databricks job run."
            )

        repair_payload = {
            "run_id": int(saved_run_id),
            "rerun_tasks": failed_tasks,
        }

        repair_history = run_info.get("repair_history", [])

        if repair_history:
            repair_payload["latest_repair_id"] = repair_history[-1].get("id")

        repair_result = databricks_request(
            host,
            token,
            "jobs/runs/repair",
            repair_payload,
        )

        pipeline.log(
            "WARNING",
            "Requested repair of failed Databricks tasks.",
            failed_tasks=failed_tasks,
            repair_result=repair_result,
        )

    else:
        pipeline.log(
            "INFO",
            "Continuing to monitor the existing Databricks run.",
            databricks_run_id=saved_run_id,
            lifecycle=lifecycle,
        )

    return int(saved_run_id)


# ============================================================
# 9. DATABRICKS DATASET EXPORT
# ============================================================

# ============================================================
# 9. DATABRICKS JOB EXECUTION
# ============================================================


def run_databricks_job(
    pipeline: Pipeline,
) -> None:  # correct definition with delta tables

    host, token, job_id = get_databricks_config()

    databricks_run_id = submit_or_repair_databricks_run(
        pipeline,
        host,
        token,
        job_id,
    )

    pipeline.log(
        "INFO",
        "Monitoring complete Databricks pipeline.",
        databricks_run_id=databricks_run_id,
        pipeline_run_id=pipeline.run_id,
    )

    # --------------------------------------------------------
    # Monitor the complete Databricks job:
    # Stages 01-06 and 11-18
    # --------------------------------------------------------

    while True:

        result = databricks_request(
            host,
            token,
            f"jobs/runs/get?run_id={databricks_run_id}",
        )

        state = result.get("state", {})

        lifecycle = state.get("life_cycle_state")
        result_state = state.get("result_state")
        state_message = state.get("state_message", "")

        pipeline.log(
            "INFO",
            "Databricks job status.",
            lifecycle=lifecycle,
            result=result_state,
            state_message=state_message,
        )

        if lifecycle == "TERMINATED":

            if result_state != "SUCCESS":
                raise RuntimeError(
                    f"Databricks job failed: " f"{result_state} - {state_message}"
                )

            break

        if lifecycle in {
            "INTERNAL_ERROR",
            "SKIPPED",
        }:
            raise RuntimeError(f"Databricks job ended unexpectedly: {state}")

        time.sleep(20)

    # --------------------------------------------------------
    # Mark notebook stages 01-06 completed
    # --------------------------------------------------------

    for stage, notebook in DATABRICKS_NOTEBOOKS:

        pipeline.stage_status(
            stage,
            "COMPLETED",
            notebook=notebook,
            databricks_run_id=databricks_run_id,
        )

    # --------------------------------------------------------
    # Mark ML stages 11-18 completed
    # These stages ran inside Databricks, not local Docker.
    # --------------------------------------------------------

    for stage, description, script in ML_STAGES:

        pipeline.stage_status(
            stage,
            "COMPLETED",
            script=script,
            execution_environment="databricks",
            databricks_run_id=databricks_run_id,
        )

    pipeline.log(
        "INFO",
        "Complete Databricks pipeline finished successfully.",
        completed_stages=[
            1,
            2,
            3,
            4,
            5,
            6,
            11,
            12,
            13,
            14,
            15,
            16,
            17,
            18,
        ],
        databricks_run_id=databricks_run_id,
    )


# def run_databricks_job(
#     pipeline: Pipeline,
# ) -> None:  # older fucntion where using parquetconversion into datarbicks run-----wrong
#     host, token, job_id = get_databricks_config()

#     databricks_run_id = submit_or_repair_databricks_run(
#         pipeline,
#         host,
#         token,
#         job_id,
#     )

#     # --------------------------------------------------------
#     # 1. Monitor Databricks job execution
#     # --------------------------------------------------------

#     while True:

#         result = databricks_request(
#             host,
#             token,
#             f"jobs/runs/get?run_id={databricks_run_id}",
#         )

#         state = result.get("state", {})

#         lifecycle = state.get("life_cycle_state")
#         result_state = state.get("result_state")
#         state_message = state.get("state_message", "")

#         pipeline.log(
#             "INFO",
#             "Databricks job status",
#             lifecycle=lifecycle,
#             result=result_state,
#             state_message=state_message,
#         )

#         if lifecycle == "TERMINATED":

#             if result_state != "SUCCESS":
#                 raise RuntimeError(
#                     f"Databricks job failed: " f"{result_state} - {state_message}"
#                 )

#             break

#         if lifecycle in {
#             "INTERNAL_ERROR",
#             "SKIPPED",
#         }:
#             raise RuntimeError(f"Databricks job ended unexpectedly: {state}")

#         time.sleep(20)

#         # --------------------------------------------------------
#         # 2. Validate and export ML datasets
#         # --------------------------------------------------------

#         export_dir_value = os.environ.get(
#             "DATABRICKS_EXPORT_DIR",
#             "",
#         ).strip()

#     export_dir = (
#         Path(export_dir_value).expanduser().resolve() if export_dir_value else None
#     )

#     export_databricks_datasets(
#         pipeline,
#         export_dir,
#     )

#     # --------------------------------------------------------
#     # 3. Mark notebook stages COMPLETED only after export
#     # --------------------------------------------------------

#     for stage, notebook in DATABRICKS_NOTEBOOKS:

#         pipeline.stage_status(
#             stage,
#             "COMPLETED",
#             notebook=notebook,
#             databricks_run_id=databricks_run_id,
#         )

#     pipeline.log(
#         "INFO",
#         "Databricks processing and all three dataset exports completed.",
#     )


# ============================================================
# 10. COMMAND-LINE ARGUMENTS
# ============================================================


def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description="Vehicle Fault Prediction master pipeline"
    )

    parser.add_argument(
        "input_path",
        nargs="?",
        type=Path,
        help="Input CSV path. Used for local mode.",
    )

    parser.add_argument(
        "--input",
        dest="input_option",
        type=Path,
        help="Alternative way to provide the input CSV.",
    )

    parser.add_argument(
        "--mode",
        choices=["local", "databricks"],
        default="local",
        help="Execution mode.",
    )

    parser.add_argument(
        "--resume",
        nargs="?",
        const="latest",
        default=None,
        metavar="RUN_ID",
        help="Resume a specific run ID, or use latest if omitted.",
    )

    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Optional custom Run ID for a new execution.",
    )

    return parser.parse_args()


# ============================================================
# 11. MAIN
# ============================================================


def main() -> int:

    args = parse_args()

    input_path: Path | None = None
    input_container_path: str | None = None
    fingerprint: str | None = None

    # --------------------------------------------------------
    # Determine input and fingerprint
    # --------------------------------------------------------

    if args.mode == "local":

        if not args.resume:

            selected_input = args.input_option or args.input_path or DEFAULT_INPUT

            input_path = validate_input_path(selected_input)

            input_container_path = container_data_path(input_path)

            fingerprint = sha256_file(input_path)

    else:

        _, _, job_id = get_databricks_config()

        fingerprint = hashlib.sha256(job_id.encode("utf-8")).hexdigest()

    # --------------------------------------------------------
    # Create a new run OR load an existing run
    # --------------------------------------------------------

    if args.resume:

        run_id, run_dir, checkpoint = load_existing_run(
            args.mode,
            args.resume,
        )

        if args.mode == "local":

            saved_input = checkpoint.get("input_path")

            if not saved_input:
                raise ValueError("Saved run does not contain an input CSV path.")

            input_path = validate_input_path(Path(saved_input))

            input_container_path = container_data_path(input_path)

            current_fingerprint = sha256_file(input_path)

            if current_fingerprint != checkpoint.get("input_fingerprint"):
                raise ValueError(
                    "The input CSV has changed since this run started. "
                    "Cannot safely resume with different input data."
                )

            checkpoint["input_container_path"] = input_container_path

        elif fingerprint != checkpoint.get("input_fingerprint"):
            raise ValueError(
                "The Databricks job configuration differs " "from the saved run."
            )

        print("\nResuming existing pipeline run:")
        print(f"Run ID:     {run_id}")
        print(f"Run folder: {run_dir}")

    else:

        run_id, run_dir, checkpoint = create_new_run(
            mode=args.mode,
            fingerprint=fingerprint,
            input_path=input_path,
            input_container_path=input_container_path,
            requested_run_id=args.run_id,
        )

        print("\nCreated new pipeline run:")
        print(f"Run ID:     {run_id}")
        print(f"Run folder: {run_dir}")

    # --------------------------------------------------------
    # Initialize the pipeline
    # --------------------------------------------------------

    pipeline = Pipeline(
        args.mode,
        run_id,
        run_dir,
        checkpoint,
    )

    pipeline.log(
        "INFO",
        "Pipeline execution started.",
        input_path=str(input_path) if input_path else None,
        resumed=bool(args.resume),
    )

    try:

        # ----------------------------------------------------
        # LOCAL MODE
        # ----------------------------------------------------

        if args.mode == "local":

            data_stage_ids = [stage for stage, _, _ in LOCAL_JOBS]

            ml_stage_ids = [stage for stage, _, _ in ML_STAGES]

            first_data_stage = pipeline.first_incomplete_stage(data_stage_ids)

            first_ml_stage = pipeline.first_incomplete_stage(ml_stage_ids)

            if first_data_stage is not None:

                pipeline.log(
                    "INFO",
                    f"Starting from incomplete data stage " f"{first_data_stage}.",
                )

                execute_local_data_stages(pipeline)

            if first_ml_stage is not None:

                pipeline.log(
                    "INFO",
                    f"Starting from incomplete ML stage " f"{first_ml_stage}.",
                )

                execute_ml_stages(pipeline)

        # ----------------------------------------------------
        # DATABRICKS MODE
        # ----------------------------------------------------

        # ----------------------------------------------------
        # DATABRICKS MODE
        # ----------------------------------------------------

        else:

            notebook_stage_ids = [stage for stage, _ in DATABRICKS_NOTEBOOKS]

            ml_stage_ids = [stage for stage, _, _ in ML_STAGES]

            all_databricks_stage_ids = notebook_stage_ids + ml_stage_ids

            first_incomplete_stage = pipeline.first_incomplete_stage(
                all_databricks_stage_ids
            )

            if first_incomplete_stage is not None:

                pipeline.log(
                    "INFO",
                    "Starting/resuming complete Databricks pipeline "
                    f"from incomplete stage {first_incomplete_stage}.",
                )

                # IMPORTANT:
                # This job executes stages 01-06 and 11-18.
                # No local Docker ML execution in Databricks mode.
                run_databricks_job(pipeline)

            else:

                pipeline.log(
                    "INFO",
                    "All Databricks pipeline stages are already completed.",
                )

        # ----------------------------------------------------
        # SUCCESS
        # ----------------------------------------------------

        pipeline.checkpoint["status"] = "COMPLETED"
        pipeline.checkpoint["completed_at"] = utc_now()
        pipeline.checkpoint["error"] = None

        pipeline.save_checkpoint()
        pipeline.save_report()

        pipeline.log(
            "INFO",
            "Pipeline completed successfully.",
        )

        print("\n" + "=" * 60)
        print("PIPELINE COMPLETED SUCCESSFULLY")
        print("=" * 60)
        print(f"Run ID:      {run_id}")
        print(f"Run folder:  {run_dir}")
        print(f"Checkpoint:  {pipeline.checkpoint_path}")
        print(f"Log:         {pipeline.log_path}")
        print(f"Report:      {pipeline.report_path}")

        return 0

    except KeyboardInterrupt:

        pipeline.checkpoint["status"] = "INTERRUPTED"
        pipeline.checkpoint["interrupted_at"] = utc_now()
        pipeline.checkpoint["error"] = "Pipeline interrupted by user."

        pipeline.save_checkpoint()
        pipeline.save_report("Pipeline interrupted by user.")

        pipeline.log(
            "WARNING",
            "Pipeline interrupted by user.",
        )

        print(
            "\nPipeline interrupted. Resume using:\n"
            f"python .\\run_pipeline.py --mode {args.mode} "
            f"--resume {run_id}",
            file=sys.stderr,
        )

        return 130

    except Exception as exc:

        pipeline.checkpoint["status"] = "FAILED"
        pipeline.checkpoint["failed_at"] = utc_now()
        pipeline.checkpoint["error"] = str(exc)

        pipeline.save_checkpoint()
        pipeline.save_report(str(exc))

        pipeline.log(
            "ERROR",
            "Pipeline failed.",
            error=str(exc),
        )

        print(
            f"\nPIPELINE FAILED: {exc}",
            file=sys.stderr,
        )

        print(
            "\nResume this same run using:\n"
            f"python .\\run_pipeline.py --mode {args.mode} "
            f"--resume {run_id}",
            file=sys.stderr,
        )

        return 1


if __name__ == "__main__":
    raise SystemExit(main())


# PS M:\projects\Resum_project\MLProject\Vehicle_Fault_Prediction> python .\run_pipeline.py --mode local --input .\data\raw\sample_small_meterpt3.csv --resume
# python .\run_pipeline.py --mode local --input .\data\raw\sample_small_meterpt3.csv
# python .\run_pipeline.py --mode databricks

# python .\run_pipeline.py --mode databricks --resume DATABRICKS_20261201T175829784900Z


# # Create virtual environment (only once)
# python -m venv .venv

# # Activate it
# .\.venv\Scripts\Activate.ps1

# # Upgrade pip
# python -m pip install --upgrade pip

# # Install orchestrator dependency
# python -m pip install python-dotenv
