# Databricks notebook source

from pyspark.sql import functions as F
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

INPUT_PATH = f"{RUN_ROOT}/data/silver_timeseries"
OUTPUT_PATH = f"{RUN_ROOT}/data/gold_labeled"

print("Pipeline run ID:", PIPELINE_RUN_ID)
print("Input:", INPUT_PATH)
print("Output:", OUTPUT_PATH)


# ============================================================
# 2. DOCUMENTED FAILURE WINDOWS
# ============================================================

failure_windows = [
    ("F1", "2020-04-18 00:00:00", "2020-04-18 23:59:59"),
    ("F2", "2020-05-29 23:30:00", "2020-05-30 06:00:00"),
    ("F3", "2020-06-05 10:00:00", "2020-06-07 14:30:00"),
    ("F4", "2020-07-15 14:30:00", "2020-07-15 19:00:00"),
]


# ============================================================
# 3. READ TIME-SERIES DATA
# ============================================================

print("\n========== READING TIME-SERIES DATA ==========")

df = spark.read.format("delta").load(INPUT_PATH)

total_input_rows = df.count()

print("Input rows:", total_input_rows)

if total_input_rows == 0:
    raise ValueError("Time-series input is empty.")

if "_run_id" not in df.columns:
    raise ValueError("Missing _run_id in time-series input.")

if "timestamp" not in df.columns:
    raise ValueError("Required timestamp column is missing.")

invalid_run_rows = df.filter(
    F.col("_run_id").isNull() | (F.col("_run_id") != PIPELINE_RUN_ID)
).count()

if invalid_run_rows > 0:
    raise ValueError("Input contains records belonging to another pipeline run.")


# ============================================================
# 4. VALIDATE TIMESTAMP
# ============================================================

print("\n========== TIMESTAMP VALIDATION ==========")

null_timestamps = df.filter(F.col("timestamp").isNull()).count()

if null_timestamps > 0:
    raise ValueError(
        f"Found {null_timestamps} null timestamps. "
        "Resolve them before target creation."
    )


# ============================================================
# 5. CREATE FAULT LABEL
# ============================================================

print("\n========== CREATING FAULT LABEL ==========")

fault_condition = F.lit(False)

for failure_id, start_time, end_time in failure_windows:

    condition = (F.col("timestamp") >= F.lit(start_time).cast("timestamp")) & (
        F.col("timestamp") <= F.lit(end_time).cast("timestamp")
    )

    fault_condition = fault_condition | condition

df = df.withColumn("fault_label", F.when(fault_condition, F.lit(1)).otherwise(F.lit(0)))


# ============================================================
# 6. CREATE FAILURE ID
# ============================================================

print("\n========== CREATING FAILURE ID ==========")

failure_id_expression = F.lit("NO_FAILURE")

for failure_id, start_time, end_time in failure_windows:

    condition = (F.col("timestamp") >= F.lit(start_time).cast("timestamp")) & (
        F.col("timestamp") <= F.lit(end_time).cast("timestamp")
    )

    failure_id_expression = F.when(condition, F.lit(failure_id)).otherwise(
        failure_id_expression
    )

df = df.withColumn("failure_id", failure_id_expression)


# ============================================================
# 7. TARGET DISTRIBUTION
# ============================================================

print("\n========== TARGET DISTRIBUTION ==========")

df.groupBy("fault_label").count().orderBy("fault_label").show()


# ============================================================
# 8. FAILURE DISTRIBUTION
# ============================================================

print("\n========== FAILURE DISTRIBUTION ==========")

df.groupBy("failure_id").count().orderBy("failure_id").show()


# ============================================================
# 9. FAILURE PERIOD SUMMARY
# ============================================================

print("\n========== FAILURE PERIOD SUMMARY ==========")

(
    df.filter(F.col("fault_label") == 1)
    .groupBy("failure_id")
    .agg(
        F.count("*").alias("fault_rows"),
        F.min("timestamp").alias("failure_start"),
        F.max("timestamp").alias("failure_end"),
    )
    .orderBy("failure_id")
    .show(truncate=False)
)


# ============================================================
# 10. TARGET PERCENTAGE
# ============================================================

print("\n========== TARGET PERCENTAGE ==========")

target_stats = df.agg(
    F.count("*").alias("total_rows"), F.sum("fault_label").alias("fault_rows")
).first()

total_rows = int(target_stats["total_rows"])
fault_rows = int(target_stats["fault_rows"] or 0)

fault_percentage = fault_rows / total_rows * 100 if total_rows > 0 else 0

print("Total rows:", total_rows)
print("Fault rows:", fault_rows)
print(f"Fault percentage: {fault_percentage:.4f}%")


# ============================================================
# 11. SAVE RUN-SPECIFIC GOLD LABELED DATA
# ============================================================

print("\n========== SAVING GOLD LABELED DATA ==========")

(
    df.write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .save(OUTPUT_PATH)
)

print("Saved to:", OUTPUT_PATH)


# ============================================================
# 12. VERIFY OUTPUT
# ============================================================

print("\n========== VERIFYING OUTPUT ==========")

saved_df = spark.read.format("delta").load(OUTPUT_PATH)

saved_rows = saved_df.count()

print("Input rows:", total_input_rows)
print("Saved rows:", saved_rows)

if saved_rows != total_input_rows:
    raise ValueError(
        f"Row count mismatch: input={total_input_rows}, output={saved_rows}"
    )

invalid_saved_run_rows = saved_df.filter(
    F.col("_run_id").isNull() | (F.col("_run_id") != PIPELINE_RUN_ID)
).count()

if invalid_saved_run_rows > 0:
    raise ValueError("Output contains records belonging to another pipeline run.")

if not {"fault_label", "failure_id"}.issubset(set(saved_df.columns)):
    raise ValueError("Required target columns are missing from output.")

saved_df.groupBy("fault_label").count().show()

print("\n========== STAGE 04 COMPLETED SUCCESSFULLY ==========")
print("Pipeline run ID:", PIPELINE_RUN_ID)
print("Output:", OUTPUT_PATH)
