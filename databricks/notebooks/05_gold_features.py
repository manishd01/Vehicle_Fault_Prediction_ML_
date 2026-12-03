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

INPUT_PATH = f"{RUN_ROOT}/data/gold_labeled"
OUTPUT_PATH = f"{RUN_ROOT}/data/gold_features"

print("Pipeline run ID:", PIPELINE_RUN_ID)
print("Input:", INPUT_PATH)
print("Output:", OUTPUT_PATH)


# ============================================================
# ============================================================
# 2. SENSOR COLUMNS
# ============================================================

sensor_columns = [
    "tp2",
    "tp3",
    "h1",
    "dv_pressure",
    "reservoirs",
    "oil_temperature",
    "motor_current",
    "caudal_impulses",
]

# ============================================================
# 3. READ LABELED DATA
# ============================================================

print("\n========== READING LABELED DATA ==========")

# df = spark.read.format("delta").load(INPUT_PATH)

# total_input_rows = df.count()


df = spark.read.format("delta").load(INPUT_PATH)

# NEW: Normalize column names to lowercase
df = df.toDF(*[column.strip().lower().replace(" ", "_") for column in df.columns])

total_input_rows = df.count()

print("Normalized columns:", df.columns)


print("Input rows:", total_input_rows)
print("Columns:", len(df.columns))

if total_input_rows == 0:
    raise ValueError("Labeled input is empty.")

if "_run_id" not in df.columns:
    raise ValueError("Missing _run_id in labeled input.")

invalid_run_rows = df.filter(
    F.col("_run_id").isNull() | (F.col("_run_id") != PIPELINE_RUN_ID)
).count()

if invalid_run_rows > 0:
    raise ValueError("Input contains records belonging to another pipeline run.")


# ============================================================
# 4. VALIDATE REQUIRED COLUMNS
# ============================================================

print("\n========== VALIDATING REQUIRED COLUMNS ==========")

missing_columns = [column for column in sensor_columns if column not in df.columns]

if missing_columns:
    raise ValueError(f"Missing required sensor columns: {missing_columns}")

for column in ["timestamp", "fault_label", "failure_id"]:
    if column not in df.columns:
        raise ValueError(f"Required column is missing: {column}")

null_timestamp_count = df.filter(F.col("timestamp").isNull()).count()

if null_timestamp_count > 0:
    raise ValueError(f"Found {null_timestamp_count} null timestamps.")


# ============================================================
# 5. WINDOW DEFINITIONS
# ============================================================

print("\n========== DEFINING WINDOWS ==========")

time_window = Window.orderBy(F.col("timestamp").asc())

rolling_window = Window.orderBy(F.col("timestamp").asc()).rowsBetween(-29, 0)


# ============================================================
# 6. LAG FEATURES
# ============================================================

print("\n========== CREATING LAG FEATURES ==========")

for sensor in sensor_columns:

    previous_column = f"{sensor}_previous"

    df = df.withColumn(previous_column, F.lag(F.col(sensor), 1).over(time_window))

    df = df.withColumn(f"{sensor}_delta", F.col(sensor) - F.col(previous_column))


# ============================================================
# 7. ROLLING FEATURES
# ============================================================

print("\n========== CREATING ROLLING FEATURES ==========")

for sensor in sensor_columns:

    df = df.withColumn(
        f"{sensor}_rolling_mean_5m", F.avg(F.col(sensor)).over(rolling_window)
    )

    df = df.withColumn(
        f"{sensor}_rolling_std_5m", F.stddev(F.col(sensor)).over(rolling_window)
    )

    df = df.withColumn(
        f"{sensor}_rolling_min_5m", F.min(F.col(sensor)).over(rolling_window)
    )

    df = df.withColumn(
        f"{sensor}_rolling_max_5m", F.max(F.col(sensor)).over(rolling_window)
    )


# ============================================================
# 8. TIME FEATURES
# ============================================================

print("\n========== CREATING TIME FEATURES ==========")

df = df.withColumn("hour", F.hour("timestamp"))

df = df.withColumn("minute", F.minute("timestamp"))

df = df.withColumn("day_of_week", F.dayofweek("timestamp"))


# ============================================================
# 9. CYCLICAL TIME FEATURES
# ============================================================

print("\n========== CREATING CYCLICAL FEATURES ==========")

pi = 3.141592653589793

df = df.withColumn("hour_sin", F.sin(2 * pi * F.col("hour") / 24))

df = df.withColumn("hour_cos", F.cos(2 * pi * F.col("hour") / 24))


# ============================================================
# 10. REMOVE TEMPORARY LAG COLUMNS
# ============================================================

print("\n========== REMOVING TEMPORARY COLUMNS ==========")

for sensor in sensor_columns:
    df = df.drop(f"{sensor}_previous")


# ============================================================
# 11. FEATURE VALIDATION
# ============================================================

print("\n========== FEATURE VALIDATION ==========")

total_output_rows = df.count()

print("Total rows:", total_output_rows)
print("Total columns:", len(df.columns))

if total_output_rows != total_input_rows:
    raise ValueError("Feature engineering unexpectedly changed the row count.")

generated_features = [
    column
    for column in df.columns
    if (
        "_delta" in column
        or "_rolling_" in column
        or column
        in [
            "hour",
            "minute",
            "day_of_week",
            "hour_sin",
            "hour_cos",
        ]
    )
]

print("\nGenerated feature columns:")
print(generated_features)

if not generated_features:
    raise ValueError("No feature columns were generated.")

print("\nSample feature data:")

df.select("timestamp", "fault_label", *generated_features[:10]).show(10, truncate=False)


# ============================================================
# 12. SAVE RUN-SPECIFIC GOLD FEATURES
# ============================================================

print("\n========== SAVING GOLD FEATURES ==========")

(
    df.write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .save(OUTPUT_PATH)
)

print("Saved to:", OUTPUT_PATH)


# ============================================================
# 13. VERIFY OUTPUT
# ============================================================

print("\n========== VERIFYING OUTPUT ==========")

saved_df = spark.read.format("delta").load(OUTPUT_PATH)

saved_rows = saved_df.count()

print("Input rows:", total_input_rows)
print("Saved rows:", saved_rows)
print("Saved columns:", len(saved_df.columns))

if saved_rows != total_input_rows:
    raise ValueError(
        f"Row count mismatch: input={total_input_rows}, output={saved_rows}"
    )

invalid_saved_run_rows = saved_df.filter(
    F.col("_run_id").isNull() | (F.col("_run_id") != PIPELINE_RUN_ID)
).count()

if invalid_saved_run_rows > 0:
    raise ValueError("Output contains records belonging to another pipeline run.")

missing_features = [
    column for column in generated_features if column not in saved_df.columns
]

if missing_features:
    raise ValueError(f"Generated features missing from output: {missing_features}")

print("\n========== STAGE 05 COMPLETED SUCCESSFULLY ==========")
print("Pipeline run ID:", PIPELINE_RUN_ID)
print("Output:", OUTPUT_PATH)
