# Databricks notebook source

# ============================================================
# STAGE 01: BRONZE INGESTION
# Project: Vehicle Fault Prediction
#
# Purpose:
#   1. Read the original CSV from Unity Catalog Volume.
#   2. Preserve the original sensor columns.
#   3. Add ingestion metadata.
#   4. Write Bronze Delta data inside this pipeline run folder.
#   5. Never overwrite data belonging to another run.
# ============================================================


# ============================================================
# 1. IMPORTS
# ============================================================

import hashlib
import pandas as pd
import re
from pathlib import Path

from pyspark.sql import functions as F

# ============================================================
# 2. NOTEBOOK PARAMETERS
# ============================================================

dbutils.widgets.text("pipeline_run_id", "UNSET_RUN_ID")
dbutils.widgets.text("catalog", "vehicle_fault_catalog")
dbutils.widgets.text("schema", "vehicle_fault_prediction")
dbutils.widgets.text("volume", "vehicle_fault_data")

# dbutils.widgets.text("source_file", "MetroPT3(AirCompressor).csv")
dbutils.widgets.text("source_file", "sample_small_meterpt3.csv")

dbutils.widgets.text("machine_id", "metropt3_compressor_01")


pipeline_run_id = dbutils.widgets.get("pipeline_run_id")
catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
volume = dbutils.widgets.get("volume")

source_file = dbutils.widgets.get("source_file")
machine_id = dbutils.widgets.get("machine_id")


# ============================================================
# 3. VALIDATE PARAMETERS
# ============================================================


def validate_identifier(value, name):

    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value):
        raise ValueError(f"Invalid {name}: {value}")

    return value


catalog = validate_identifier(catalog, "catalog")
schema = validate_identifier(schema, "schema")
volume = validate_identifier(volume, "volume")


if not re.fullmatch(r"[A-Za-z0-9_-]+", pipeline_run_id):
    raise ValueError(f"Invalid pipeline_run_id: {pipeline_run_id}")

if pipeline_run_id == "UNSET_RUN_ID":
    raise ValueError("pipeline_run_id was not supplied by run_pipeline.py.")

if not source_file or Path(source_file).name != source_file:
    raise ValueError("source_file must be a filename, not a directory path.")


# ============================================================
# 4. BUILD RUN-SPECIFIC VOLUME PATHS
# ============================================================

volume_root = f"/Volumes/{catalog}/{schema}/{volume}"

source_path = f"{volume_root}/{source_file}"

run_root = f"{volume_root}/pipeline_runs/{pipeline_run_id}"

bronze_path = f"{run_root}/data/bronze"


# ============================================================
# 5. DISPLAY RUN CONFIGURATION
# ============================================================

print("=" * 70)
print("VEHICLE FAULT PREDICTION - BRONZE INGESTION")
print("=" * 70)

print("Pipeline Run ID:", pipeline_run_id)
print("Catalog:", catalog)
print("Schema:", schema)
print("Volume:", volume)

print("Source file:", source_path)
print("Run directory:", run_root)
print("Bronze output:", bronze_path)


# ============================================================
# 6. VALIDATE SOURCE FILE
# ============================================================

input_file = Path(source_path)

if not input_file.is_file():

    raise FileNotFoundError(
        f"Source file not found: {source_path}\n"
        "Upload the source CSV into the configured "
        "Unity Catalog Volume."
    )


# ============================================================
# 7. CALCULATE SOURCE FILE SHA256
# ============================================================

sha256 = hashlib.sha256()

with open(source_path, "rb") as file:

    while True:

        chunk = file.read(8 * 1024 * 1024)

        if not chunk:
            break

        sha256.update(chunk)


source_hash = sha256.hexdigest()


print("Source SHA256:", source_hash)

# ============================================================
#
# ============================================================
# 8. DETECT FILE FORMAT AND READ SOURCE DATA
# ============================================================

with open(source_path, "rb") as file:
    file_signature = file.read(16)

if file_signature.startswith(b"PK\x03\x04"):
    print("Detected Excel workbook.")

    # pandas_df = pd.read_excel(source_path, engine="openpyxl")

    # if pandas_df.empty:
    #     raise ValueError("Excel source dataset contains zero records.")

    # df = spark.createDataFrame(pandas_df)

    # =------------------------
    # NEW: Read Excel workbook
    pandas_df = pd.read_excel(source_path, engine="openpyxl")

    if pandas_df.empty:
        raise ValueError("Excel source dataset contains zero records.")

    # NEW: Remove automatically generated Excel index columns
    unnamed_columns = [
        column
        for column in pandas_df.columns
        if str(column).strip().lower().startswith("unnamed:")
    ]

    if unnamed_columns:
        print(f"Removing unnecessary index columns: {unnamed_columns}")
        pandas_df = pandas_df.drop(columns=unnamed_columns)

    # NEW: Normalize column names for Delta compatibility
    pandas_df.columns = [
        str(column).strip().lower().replace(" ", "_") for column in pandas_df.columns
    ]

    print("Final input columns:", pandas_df.columns.tolist())

    # Convert Pandas DataFrame to Spark DataFrame
    df = spark.createDataFrame(pandas_df)


else:
    print("Detected CSV file.")

    df = (
        spark.read.format("csv")
        .option("header", "true")
        .option("inferSchema", "true")
        .option("timestampFormat", "yyyy-MM-dd HH:mm:ss")
        .option("mode", "PERMISSIVE")
        .load(source_path)
    )

print("Input rows:", df.count())
print("Input columns:", len(df.columns))
df.printSchema()


# # ============================================================
# # 8. READ RAW CSV USING SPARK
# # ============================================================

# df = (
#     spark.read.format("csv")
#     .option("header", "true")
#     .option("inferSchema", "true")
#     .option("timestampFormat", "yyyy-MM-dd HH:mm:ss")
#     .option("mode", "PERMISSIVE")
#     .load(source_path)
# )


# ============================================================
# 9. VALIDATE INPUT DATA
# ============================================================

if not df.columns:
    raise ValueError("Source CSV contains no columns.")

if len(df.columns) != len(set(df.columns)):
    raise ValueError("Duplicate column names detected.")

# Normalize column names
df = df.toDF(*[c.strip().replace("\ufeff", "").lower() for c in df.columns])

# Detect timestamp column
timestamp_candidates = ["timestamp", "time", "datetime", "date"]

timestamp_col = next((c for c in timestamp_candidates if c in df.columns), None)

if timestamp_col is None:
    raise ValueError(f"Timestamp column not found. Available columns: {df.columns}")

# Standardize the column name
if timestamp_col != "timestamp":
    df = df.withColumnRenamed(timestamp_col, "timestamp")

if "machine_id" in df.columns:
    raise ValueError(
        "Source already contains machine_id. "
        "Review the source schema before adding metadata."
    )

row_count = df.count()

if row_count == 0:
    raise ValueError("Source dataset contains zero records.")

print("Input rows:", row_count)
print("Input columns:", len(df.columns))

df.printSchema()


# ============================================================
# 10. ADD BRONZE METADATA
# ============================================================

bronze_df = (
    df.withColumn("machine_id", F.lit(machine_id))
    .withColumn("_source_file", F.lit(source_file))
    .withColumn("_source_file_sha256", F.lit(source_hash))
    .withColumn("_ingested_at", F.current_timestamp())
    .withColumn("_run_id", F.lit(pipeline_run_id))
)


# ============================================================
# 11. WRITE RUN-SPECIFIC BRONZE DELTA DATA
# ============================================================

print("\n========== SAVING BRONZE DATA ==========")

print("Pipeline Run ID:", pipeline_run_id)
print("Output path:", bronze_path)

# This overwrite is restricted to this run's Bronze path.
# It cannot overwrite another run's Bronze data.
#
# Re-running the same run is idempotent: it replaces only
# that run's Bronze output instead of appending duplicates.

(
    bronze_df.write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .save(bronze_path)
)


# ============================================================
# 12. VERIFY BRONZE OUTPUT
# ============================================================

print("\n========== VERIFYING BRONZE OUTPUT ==========")

saved_df = spark.read.format("delta").load(bronze_path)

saved_count = saved_df.count()

if saved_count != row_count:
    raise ValueError(
        f"Bronze verification failed. "
        f"Expected {row_count} rows, found {saved_count}."
    )

saved_run_ids = {
    row["_run_id"] for row in saved_df.select("_run_id").distinct().collect()
}

if saved_run_ids != {pipeline_run_id}:
    raise ValueError("Bronze output contains an unexpected pipeline run ID.")

print("Source rows:", row_count)
print("Saved rows:", saved_count)
print("Run ID:", pipeline_run_id)

saved_df.printSchema()


# ============================================================
# 13. SAMPLE RECORDS
# ============================================================

display(
    saved_df.select(
        "machine_id",
        "timestamp",
        "_source_file",
        "_source_file_sha256",
        "_ingested_at",
        "_run_id",
    ).limit(10)
)


# ============================================================
# 14. FINAL SUMMARY
# ============================================================

print("=" * 70)
print("BRONZE INGESTION SUCCESSFUL")
print("=" * 70)

print("Pipeline Run ID:", pipeline_run_id)
print("Source file:", source_file)
print("Source SHA256:", source_hash)
print("Input rows:", row_count)
print("Saved rows:", saved_count)
print("Bronze Delta path:", bronze_path)

print("\nNext stage: 02_silver_quality.py")
