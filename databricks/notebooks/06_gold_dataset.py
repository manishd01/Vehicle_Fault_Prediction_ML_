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

INPUT_PATH = f"{RUN_ROOT}/data/gold_features"

TRAIN_PATH = f"{RUN_ROOT}/data/processed/train"
VALIDATION_PATH = f"{RUN_ROOT}/data/processed/validation"
TEST_PATH = f"{RUN_ROOT}/data/processed/test"

print("Pipeline run ID:", PIPELINE_RUN_ID)
print("Input:", INPUT_PATH)


# ============================================================
# 2. READ FEATURE DATA
# ============================================================

print("\n========== READING GOLD FEATURES ==========")

df = spark.read.format("delta").load(INPUT_PATH)

total_rows = df.count()

print("Total rows:", total_rows)
print("Total columns:", len(df.columns))

if total_rows == 0:
    raise ValueError("Feature dataset is empty.")

if "_run_id" not in df.columns:
    raise ValueError("Missing _run_id in feature dataset.")

invalid_run_rows = df.filter(
    F.col("_run_id").isNull() | (F.col("_run_id") != PIPELINE_RUN_ID)
).count()

if invalid_run_rows > 0:
    raise ValueError("Feature dataset contains records from another pipeline run.")

required_columns = ["timestamp", "fault_label"]

missing_columns = [column for column in required_columns if column not in df.columns]

if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")


# ============================================================
# 3. VALIDATE TIMESTAMPS AND LABELS
# ============================================================

print("\n========== DATA VALIDATION ==========")

null_timestamps = df.filter(F.col("timestamp").isNull()).count()

null_labels = df.filter(F.col("fault_label").isNull()).count()

invalid_labels = df.filter(~F.col("fault_label").isin(0, 1)).count()

print("Null timestamps:", null_timestamps)
print("Null labels:", null_labels)
print("Invalid labels:", invalid_labels)

if null_timestamps > 0 or null_labels > 0 or invalid_labels > 0:
    raise ValueError("Dataset contains invalid timestamps or target labels.")


# ============================================================
# 4. OVERALL TARGET DISTRIBUTION
# ============================================================

print("\n========== OVERALL TARGET DISTRIBUTION ==========")

df.groupBy("fault_label").count().orderBy("fault_label").show()


# ============================================================
# 5. CALCULATE CHRONOLOGICAL SPLIT BOUNDARIES
# ============================================================

# ============================================================
# 5. CONFIGURE STRATIFIED SPLIT
# ============================================================

print("\n========== CONFIGURING STRATIFIED SPLIT ==========")

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

RANDOM_SEED = 42

print("Training ratio:", TRAIN_RATIO)
print("Validation ratio:", VALIDATION_RATIO)
print("Testing ratio:", TEST_RATIO)
print("Random seed:", RANDOM_SEED)

# Check that both classes have enough records.
class_counts = {
    row["fault_label"]: row["count"]
    for row in df.groupBy("fault_label").count().collect()
}

for label in [0, 1]:
    count = class_counts.get(label, 0)

    print(f"Label {label}: {count} rows")

    if count < 3:
        raise ValueError(
            f"Label {label} has only {count} rows. "
            "At least 3 rows are required to distribute this class "
            "across train, validation and test."
        )

# print("\n========== CALCULATING SPLIT BOUNDARIES ==========")

# split_points = df.selectExpr(
#     """
#     percentile_approx(
#         CAST(timestamp AS BIGINT),
#         0.70,
#         10000
#     ) AS train_boundary
#     """,
#     """
#     percentile_approx(
#         CAST(timestamp AS BIGINT),
#         0.85,
#         10000
#     ) AS validation_boundary
#     """,
# ).first()

# train_boundary = split_points["train_boundary"]
# validation_boundary = split_points["validation_boundary"]

# if train_boundary is None or validation_boundary is None:
#     raise ValueError("Unable to calculate chronological split boundaries.")

# if train_boundary >= validation_boundary:
#     raise ValueError("Invalid chronological split boundaries.")

# print("Training boundary:", train_boundary)
# print("Validation boundary:", validation_boundary)


# # ============================================================
# # 6. CREATE CHRONOLOGICAL DATA SPLITS
# # ============================================================

# print("\n========== CREATING DATA SPLITS ==========")

# timestamp_seconds = F.col("timestamp").cast("long")

# train_df = df.filter(timestamp_seconds <= F.lit(train_boundary))

# validation_df = df.filter(
#     (timestamp_seconds > F.lit(train_boundary))
#     & (timestamp_seconds <= F.lit(validation_boundary))
# )

# test_df = df.filter(timestamp_seconds > F.lit(validation_boundary))

# ============================================================
# 6. CREATE STRATIFIED DATA SPLITS
# ============================================================

print("\n========== CREATING STRATIFIED DATA SPLITS ==========")

# Randomly order records independently within each label.
split_window = Window.partitionBy("fault_label").orderBy(F.rand(RANDOM_SEED))

# Calculate each row's position and total class count.
split_df = df.withColumn(
    "_split_row_number", F.row_number().over(split_window)
).withColumn("_class_count", F.count("*").over(Window.partitionBy("fault_label")))

# Calculate the number of records assigned to each split.
split_df = split_df.withColumn(
    "_train_size",
    F.least(
        F.greatest(F.floor(F.col("_class_count") * TRAIN_RATIO + 0.5), F.lit(1)),
        F.col("_class_count") - 2,
    ),
).withColumn(
    "_validation_size",
    F.least(
        F.greatest(F.floor(F.col("_class_count") * VALIDATION_RATIO + 0.5), F.lit(1)),
        F.col("_class_count") - F.col("_train_size") - 1,
    ),
)

# Assign each record to exactly one split.
split_df = split_df.withColumn(
    "_dataset_split",
    F.when(F.col("_split_row_number") <= F.col("_train_size"), F.lit("train"))
    .when(
        F.col("_split_row_number") <= F.col("_train_size") + F.col("_validation_size"),
        F.lit("validation"),
    )
    .otherwise(F.lit("test")),
)

# Create final datasets and remove temporary columns.
temporary_columns = [
    "_split_row_number",
    "_class_count",
    "_train_size",
    "_validation_size",
    "_dataset_split",
]

train_df = split_df.filter(F.col("_dataset_split") == "train").drop(*temporary_columns)

validation_df = split_df.filter(F.col("_dataset_split") == "validation").drop(
    *temporary_columns
)

test_df = split_df.filter(F.col("_dataset_split") == "test").drop(*temporary_columns)


# ============================================================
# 7. VERIFY SPLIT COUNTS
# ============================================================

print("\n========== SPLIT COUNTS ==========")

train_count = train_df.count()
validation_count = validation_df.count()
test_count = test_df.count()

print("Total rows:", total_rows)
print("Train rows:", train_count)
print("Validation rows:", validation_count)
print("Test rows:", test_count)

if train_count == 0 or validation_count == 0 or test_count == 0:
    raise ValueError("At least one stratified split is empty.")

if train_count + validation_count + test_count != total_rows:
    raise ValueError("Split row counts do not match the original dataset.")


# NEW: Verify no duplicate or missing records

print("\n========== VERIFYING ROW PRESERVATION ==========")

original_ids = df.select("_run_id").count()

combined_df = train_df.unionByName(validation_df).unionByName(test_df)

combined_count = combined_df.count()

if combined_count != total_rows:
    raise ValueError("Combined split count does not match original dataset.")

print("Original rows:", total_rows)
print("Combined split rows:", combined_count)
print("Row preservation count check passed.")
# ============================================================
# 8. TARGET DISTRIBUTION PER SPLIT
# ============================================================

print("\n========== TRAIN TARGET DISTRIBUTION ==========")

train_df.groupBy("fault_label").count().orderBy("fault_label").show()

print("\n========== VALIDATION TARGET DISTRIBUTION ==========")

validation_df.groupBy("fault_label").count().orderBy("fault_label").show()

print("\n========== TEST TARGET DISTRIBUTION ==========")

test_df.groupBy("fault_label").count().orderBy("fault_label").show()


# ============================================================
# 9. CHECK FAULT CLASS AVAILABILITY
# ============================================================


# ============================================================
# 9. CHECK FAULT CLASS AVAILABILITY
# ============================================================

print("\n========== CLASS AVAILABILITY CHECK ==========")


def check_fault_classes(dataset, dataset_name):

    present_classes = {
        row["fault_label"] for row in dataset.select("fault_label").distinct().collect()
    }

    if present_classes != {0, 1}:
        raise ValueError(
            f"{dataset_name} must contain both fault classes. "
            f"Found classes: {present_classes}"
        )

    print(f"{dataset_name}: Both normal and fault classes are present.")


check_fault_classes(train_df, "Training")
check_fault_classes(validation_df, "Validation")
check_fault_classes(test_df, "Testing")


# print("\n========== CLASS AVAILABILITY CHECK ==========")


# def check_fault_classes(dataset, dataset_name):

#     present_classes = {
#         row["fault_label"] for row in dataset.select("fault_label").distinct().collect()
#     }

#     if 0 not in present_classes or 1 not in present_classes:
#         print(
#             f"WARNING: {dataset_name} does not contain both "
#             "fault classes. Classification metrics may be unreliable."
#         )
#     else:
#         print(f"{dataset_name}: Both normal and fault classes are present.")


# check_fault_classes(train_df, "Training")
# check_fault_classes(validation_df, "Validation")
# check_fault_classes(test_df, "Testing")


# ============================================================
# 10. DATE RANGE VERIFICATION
# ============================================================

print("\n========== TRAIN DATE RANGE ==========")

train_df.agg(
    F.min("timestamp").alias("start_timestamp"),
    F.max("timestamp").alias("end_timestamp"),
).show(truncate=False)

print("\n========== VALIDATION DATE RANGE ==========")

validation_df.agg(
    F.min("timestamp").alias("start_timestamp"),
    F.max("timestamp").alias("end_timestamp"),
).show(truncate=False)

print("\n========== TEST DATE RANGE ==========")

test_df.agg(
    F.min("timestamp").alias("start_timestamp"),
    F.max("timestamp").alias("end_timestamp"),
).show(truncate=False)


# ============================================================
# 11. SAVE TRAIN DATASET
# ============================================================

print("\n========== SAVING TRAIN DATA ==========")

(
    train_df.write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .save(TRAIN_PATH)
)


# ============================================================
# 12. SAVE VALIDATION DATASET
# ============================================================

print("\n========== SAVING VALIDATION DATA ==========")

(
    validation_df.write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .save(VALIDATION_PATH)
)


# ============================================================
# 13. SAVE TEST DATASET
# ============================================================

print("\n========== SAVING TEST DATA ==========")

(
    test_df.write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .save(TEST_PATH)
)


# ============================================================
# 14. VERIFY SAVED DATASETS
# ============================================================

print("\n========== VERIFYING SAVED DATASETS ==========")

saved_datasets = [
    ("TRAIN", TRAIN_PATH, train_count),
    ("VALIDATION", VALIDATION_PATH, validation_count),
    ("TEST", TEST_PATH, test_count),
]

for dataset_name, dataset_path, expected_count in saved_datasets:

    saved_df = spark.read.format("delta").load(dataset_path)

    actual_count = saved_df.count()

    print(dataset_name, "| Expected:", expected_count, "| Saved:", actual_count)

    if actual_count != expected_count:
        raise ValueError(f"{dataset_name} row count mismatch.")

    invalid_rows = saved_df.filter(
        F.col("_run_id").isNull() | (F.col("_run_id") != PIPELINE_RUN_ID)
    ).count()

    if invalid_rows > 0:
        raise ValueError(f"{dataset_name} contains records from another run.")


# ============================================================
# 15. FINAL COMPLETION SUMMARY
# ============================================================

print("\n========== STAGE 06 COMPLETED SUCCESSFULLY ==========")

print("Pipeline run ID:", PIPELINE_RUN_ID)
print("Train path:", TRAIN_PATH)
print("Validation path:", VALIDATION_PATH)
print("Test path:", TEST_PATH)

print("Total rows:", total_rows)
print("Train rows:", train_count)
print("Validation rows:", validation_count)
print("Test rows:", test_count)
