# Databricks notebook source

from pyspark.sql import functions as F
from pyspark.sql.window import Window
import re

# ============================================================
# 1. PIPELINE CONFIGURATION
# ============================================================

dbutils.widgets.text("pipeline_run_id", "")
dbutils.widgets.text("catalog", "vehicle_fault_catalog")
dbutils.widgets.text("schema", "vehicle_fault_prediction")
dbutils.widgets.text("volume", "vehicle_fault_volume")

PIPELINE_RUN_ID = dbutils.widgets.get("pipeline_run_id").strip()
CATALOG = dbutils.widgets.get("catalog").strip()
SCHEMA = dbutils.widgets.get("schema").strip()
VOLUME = dbutils.widgets.get("volume").strip()

if not re.fullmatch(r"[A-Za-z0-9_-]+", PIPELINE_RUN_ID):
    raise ValueError("Invalid or missing pipeline_run_id.")

for name, value in {
    "catalog": CATALOG,
    "schema": SCHEMA,
    "volume": VOLUME,
}.items():
    if not re.fullmatch(r"[A-Za-z0-9_]+", value):
        raise ValueError(f"Invalid {name}: {value}")

RUN_ROOT = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}" f"/pipeline_runs/{PIPELINE_RUN_ID}"

INPUT_PATH = f"{RUN_ROOT}/data/silver"
OUTPUT_PATH = f"{RUN_ROOT}/data/silver_timeseries"

print("Pipeline run ID:", PIPELINE_RUN_ID)
print("Input path:", INPUT_PATH)
print("Output path:", OUTPUT_PATH)


# ============================================================
# 2. READ SILVER DATA
# ============================================================

print("\n========== LOADING SILVER DATA ==========")

df = spark.read.format("delta").load(INPUT_PATH)

total_rows = df.count()

print("Input rows:", total_rows)
print("Input columns:", len(df.columns))

if "_run_id" not in df.columns:
    raise ValueError("Missing _run_id in Silver input.")

if "timestamp" not in df.columns:
    raise ValueError("Missing timestamp column in Silver input.")

if total_rows == 0:
    raise ValueError("Silver input is empty. Cannot prepare time-series data.")

invalid_run_rows = df.filter(
    F.col("_run_id").isNull() | (F.col("_run_id") != PIPELINE_RUN_ID)
).count()

if invalid_run_rows > 0:
    raise ValueError(
        f"Silver input contains {invalid_run_rows} rows "
        "belonging to another or invalid pipeline run."
    )


# ============================================================
# 3. TIMESTAMP VALIDATION
# ============================================================

print("\n========== TIMESTAMP VALIDATION ==========")

null_timestamp_count = df.filter(F.col("timestamp").isNull()).count()

print("Null timestamps:", null_timestamp_count)

if null_timestamp_count > 0:
    raise ValueError(
        "Silver input contains null timestamps. "
        "Resolve these records before time-series preparation."
    )


# ============================================================
# 4. DUPLICATE TIMESTAMP CHECK
# ============================================================

print("\n========== DUPLICATE TIMESTAMP CHECK ==========")

duplicate_stats = (
    df.groupBy("timestamp")
    .count()
    .filter(F.col("count") > 1)
    .agg(F.coalesce(F.sum(F.col("count") - 1), F.lit(0)).alias("duplicate_rows"))
    .first()
)

duplicate_timestamp_rows = int(duplicate_stats["duplicate_rows"] or 0)

print("Duplicate timestamp rows:", duplicate_timestamp_rows)

if duplicate_timestamp_rows > 0:
    print("WARNING: Duplicate timestamps found.")

    (
        df.groupBy("timestamp")
        .count()
        .filter(F.col("count") > 1)
        .orderBy("timestamp")
        .show(20, truncate=False)
    )


# ============================================================
# 5. CHRONOLOGICAL WINDOW
# ============================================================

print("\n========== CREATING TIME ORDER ==========")

# Use original CSV index as a tie-breaker when available.
# This preserves deterministic ordering for equal timestamps.

order_columns = [F.col("timestamp").asc()]

if "_c0" in df.columns:
    order_columns.append(F.col("_c0").asc())

time_window = Window.orderBy(*order_columns)


# ============================================================
# 6. CALCULATE TIME SINCE PREVIOUS READING
# ============================================================

print("\n========== CALCULATING TIME GAPS ==========")

df = df.withColumn("previous_timestamp", F.lag("timestamp").over(time_window))

df = df.withColumn(
    "time_since_previous_seconds",
    F.unix_timestamp("timestamp") - F.unix_timestamp("previous_timestamp"),
)

df = df.drop("previous_timestamp")


# ============================================================
# 7. TIME GAP SUMMARY
# ============================================================

print("\n========== TIME GAP SUMMARY ==========")

df.select(
    F.min("time_since_previous_seconds").alias("min_gap_seconds"),
    F.max("time_since_previous_seconds").alias("max_gap_seconds"),
    F.avg("time_since_previous_seconds").alias("avg_gap_seconds"),
).show(truncate=False)


# ============================================================
# 8. TIMESTAMP RANGE
# ============================================================

print("\n========== TIMESTAMP RANGE ==========")

df.select(
    F.min("timestamp").alias("start_time"),
    F.max("timestamp").alias("end_time"),
).show(truncate=False)


# ============================================================
# 9. VERIFY FIRST AND LAST RECORDS
# ============================================================

print("\n========== FIRST RECORDS ==========")

(
    df.orderBy("timestamp")
    .select("timestamp", "time_since_previous_seconds")
    .show(10, truncate=False)
)

print("\n========== LAST RECORDS ==========")

(
    df.orderBy(F.col("timestamp").desc())
    .select("timestamp", "time_since_previous_seconds")
    .show(10, truncate=False)
)


# ============================================================
# 10. SAVE RUN-SPECIFIC TIME-SERIES DATA
# ============================================================

print("\n========== SAVING TIME-SERIES DATA ==========")

(
    df.write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .save(OUTPUT_PATH)
)

print("Saved time-series data to:", OUTPUT_PATH)


# ============================================================
# 11. VERIFY OUTPUT
# ============================================================

print("\n========== VERIFYING OUTPUT ==========")

saved_df = spark.read.format("delta").load(OUTPUT_PATH)

saved_rows = saved_df.count()

print("Input rows:", total_rows)
print("Saved rows:", saved_rows)

if saved_rows != total_rows:
    raise ValueError(f"Row count mismatch: input={total_rows}, output={saved_rows}")

invalid_saved_run_rows = saved_df.filter(
    F.col("_run_id").isNull() | (F.col("_run_id") != PIPELINE_RUN_ID)
).count()

if invalid_saved_run_rows > 0:
    raise ValueError("Output contains records belonging to another pipeline run.")

saved_df.printSchema()

print("\n========== STAGE 03 COMPLETED SUCCESSFULLY ==========")
print("Pipeline run ID:", PIPELINE_RUN_ID)
print("Output:", OUTPUT_PATH)
