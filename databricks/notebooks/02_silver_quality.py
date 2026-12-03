# Databricks notebook source

# ============================================================
# STAGE 02: SILVER DATA QUALITY
# Project: Vehicle Fault Prediction
#
# Purpose:
#   1. Read Bronze data from the current pipeline run.
#   2. Perform data quality checks.
#   3. Quarantine records with null timestamps.
#   4. Save clean Silver data.
#   5. Save quality metrics.
#   6. Keep every output isolated by pipeline_run_id.
# ============================================================


# ============================================================
# 1. IMPORTS
# ============================================================

import re

from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType,
    StructField,
    StringType,
    LongType,
    TimestampType,
)

# ============================================================
# 2. NOTEBOOK PARAMETERS
# ============================================================

dbutils.widgets.text("pipeline_run_id", "UNSET_RUN_ID")
dbutils.widgets.text("catalog", "vehicle_fault_catalog")
dbutils.widgets.text("schema", "vehicle_fault_prediction")
dbutils.widgets.text("volume", "vehicle_fault_data")


pipeline_run_id = dbutils.widgets.get("pipeline_run_id")
catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
volume = dbutils.widgets.get("volume")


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
    raise ValueError("pipeline_run_id was not supplied by the pipeline.")


# ============================================================
# 4. BUILD RUN-SPECIFIC PATHS
# ============================================================

volume_root = f"/Volumes/{catalog}/{schema}/{volume}"

run_root = f"{volume_root}/pipeline_runs/{pipeline_run_id}"

bronze_path = f"{run_root}/data/bronze"

silver_path = f"{run_root}/data/silver"

quarantine_path = f"{run_root}/data/quarantine"

quality_metrics_path = f"{run_root}/data/quality_metrics"


# ============================================================
# 5. DISPLAY CONFIGURATION
# ============================================================

print("=" * 70)
print("VEHICLE FAULT PREDICTION - SILVER QUALITY")
print("=" * 70)

print("Pipeline Run ID:", pipeline_run_id)

print("Bronze input:", bronze_path)
print("Silver output:", silver_path)
print("Quarantine output:", quarantine_path)
print("Quality metrics output:", quality_metrics_path)


# ============================================================
# 6. READ BRONZE DATA
# ============================================================

print("\n========== READING BRONZE DATA ==========")

df = spark.read.format("delta").load(bronze_path)

total_rows = df.count()

print("Total rows:", total_rows)
print("Total columns:", len(df.columns))

if total_rows == 0:
    raise ValueError("Bronze dataset is empty.")

if "timestamp" not in df.columns:
    raise ValueError("Required timestamp column is missing.")

if "_run_id" not in df.columns:
    raise ValueError("Bronze data does not contain _run_id.")


# Validate that Bronze belongs to this pipeline run.

bronze_run_ids = {row["_run_id"] for row in df.select("_run_id").distinct().collect()}

if bronze_run_ids != {pipeline_run_id}:
    raise ValueError("Bronze data contains an unexpected pipeline run ID.")

df.printSchema()


# ============================================================
# 7. NULL CHECK FOR ALL COLUMNS
# ============================================================

print("\n========== NULL CHECK ==========")

null_expressions = [
    F.sum(F.when(F.col(column).isNull(), 1).otherwise(0)).alias(f"null_{i}")
    for i, column in enumerate(df.columns)
]

null_stats = df.agg(*null_expressions).first()

metric_rows = [("total_rows", total_rows, "INFO", pipeline_run_id)]

for i, column in enumerate(df.columns):

    null_count = int(null_stats[f"null_{i}"] or 0)

    print(f"{column}: {null_count} null values")

    metric_rows.append(
        (
            f"null_count_{column}",
            null_count,
            "PASS" if null_count == 0 else "WARNING",
            pipeline_run_id,
        )
    )


# ============================================================
# 8. TIMESTAMP VALIDATION
# ============================================================

print("\n========== TIMESTAMP CHECK ==========")

null_timestamp_rows = df.filter(F.col("timestamp").isNull()).count()

print("Null timestamps:", null_timestamp_rows)

metric_rows.append(
    (
        "null_timestamp_rows",
        null_timestamp_rows,
        "PASS" if null_timestamp_rows == 0 else "WARNING",
        pipeline_run_id,
    )
)


# ============================================================
# 9. DUPLICATE TIMESTAMP CHECK
# ============================================================

print("\n========== DUPLICATE TIMESTAMP CHECK ==========")

duplicate_timestamp_rows = (
    df.groupBy("timestamp")
    .count()
    .filter(F.col("count") > 1)
    .agg(F.coalesce(F.sum(F.col("count") - 1), F.lit(0)).alias("duplicate_rows"))
    .first()["duplicate_rows"]
)

duplicate_timestamp_rows = int(duplicate_timestamp_rows or 0)

print("Duplicate timestamp rows:", duplicate_timestamp_rows)

metric_rows.append(
    (
        "duplicate_timestamp_rows",
        duplicate_timestamp_rows,
        "PASS" if duplicate_timestamp_rows == 0 else "WARNING",
        pipeline_run_id,
    )
)


# ============================================================
# 10. ORIGINAL INDEX CHECK
# ============================================================

print("\n========== ORIGINAL INDEX CHECK ==========")

index_column = None

if "_c0" in df.columns:
    index_column = "_c0"

elif "Unnamed: 0" in df.columns:
    index_column = "Unnamed: 0"


if index_column:

    duplicate_index_rows = (
        df.groupBy(index_column)
        .count()
        .filter(F.col("count") > 1)
        .agg(F.coalesce(F.sum(F.col("count") - 1), F.lit(0)).alias("duplicate_rows"))
        .first()["duplicate_rows"]
    )

    duplicate_index_rows = int(duplicate_index_rows or 0)

    print("Index column:", index_column)

    print("Duplicate index rows:", duplicate_index_rows)

    metric_rows.append(
        (
            "duplicate_index_rows",
            duplicate_index_rows,
            "PASS" if duplicate_index_rows == 0 else "WARNING",
            pipeline_run_id,
        )
    )


# ============================================================
# 11. CREATE QUARANTINE DATA
# ============================================================

print("\n========== QUARANTINE INVALID RECORDS ==========")

# Records with missing timestamps are quarantined.
# Sensor outliers are not removed without domain validation.

quarantine_df = df.filter(F.col("timestamp").isNull())

quarantine_count = quarantine_df.count()

print("Quarantined records:", quarantine_count)

(
    quarantine_df.write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .save(quarantine_path)
)


# ============================================================
# 12. CREATE CLEAN SILVER DATA
# ============================================================

print("\n========== CREATE SILVER DATA ==========")

silver_df = df.filter(F.col("timestamp").isNotNull())

silver_count = silver_df.count()

print("Silver rows:", silver_count)

(
    silver_df.write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .save(silver_path)
)


# ============================================================
# 13. SAVE DATA QUALITY METRICS
# ============================================================

print("\n========== SAVE QUALITY METRICS ==========")

metrics_schema = StructType(
    [
        StructField("metric_name", StringType(), False),
        StructField("metric_value", LongType(), False),
        StructField("status", StringType(), False),
        StructField("run_id", StringType(), False),
    ]
)

metrics_df = spark.createDataFrame(metric_rows, schema=metrics_schema).withColumn(
    "checked_at", F.current_timestamp()
)

(
    metrics_df.write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .save(quality_metrics_path)
)


# ============================================================
# 14. VERIFY OUTPUTS
# ============================================================

print("\n========== VERIFYING OUTPUTS ==========")

saved_silver = spark.read.format("delta").load(silver_path)

saved_quarantine = spark.read.format("delta").load(quarantine_path)

saved_metrics = spark.read.format("delta").load(quality_metrics_path)

saved_silver_count = saved_silver.count()

saved_quarantine_count = saved_quarantine.count()

saved_metrics_count = saved_metrics.count()

print("Expected source rows:", total_rows)
print("Saved Silver rows:", saved_silver_count)
print("Saved quarantine rows:", saved_quarantine_count)
print("Saved metric rows:", saved_metrics_count)

if saved_silver_count != silver_count:
    raise ValueError("Silver row-count verification failed.")

if saved_quarantine_count != quarantine_count:
    raise ValueError("Quarantine row-count verification failed.")

if saved_silver_count + saved_quarantine_count != total_rows:
    raise ValueError("Silver and quarantine counts do not match Bronze.")

saved_run_ids = {
    row["_run_id"] for row in saved_silver.select("_run_id").distinct().collect()
}

if saved_run_ids and saved_run_ids != {pipeline_run_id}:
    raise ValueError("Silver output contains an unexpected pipeline run ID.")

metric_run_ids = {
    row["run_id"] for row in saved_metrics.select("run_id").distinct().collect()
}

if metric_run_ids != {pipeline_run_id}:
    raise ValueError("Quality metrics contain an unexpected run ID.")


# ============================================================
# 15. FINAL SUMMARY
# ============================================================

print("=" * 70)
print("SILVER QUALITY STAGE COMPLETED")
print("=" * 70)

print("Pipeline Run ID:", pipeline_run_id)

print("Bronze input:", bronze_path)
print("Silver output:", silver_path)
print("Quarantine output:", quarantine_path)
print("Quality metrics:", quality_metrics_path)

print("Bronze rows:", total_rows)
print("Silver rows:", saved_silver_count)
print("Quarantine rows:", saved_quarantine_count)

print("\nNext stage: 03_silver_timeseries.py")
