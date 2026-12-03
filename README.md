# Vehicle Fault Prediction

[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](https://docs.docker.com/compose/)
[![PySpark](https://img.shields.io/badge/PySpark-Data%20Processing-E25A1C?logo=apachespark&logoColor=white)](https://spark.apache.org/)
[![Python](https://img.shields.io/badge/Python-ML%20%26%20API-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Inference-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![ONNX](https://img.shields.io/badge/ONNX-Runtime-005CED)](https://onnxruntime.ai/)

An end-to-end machine learning project for predicting faults in a MetroPT-3 air-compressor system from time-series sensor data. The repository includes data ingestion, validation, feature engineering, model training and tuning, experiment tracking, ONNX export, benchmarking, an inference API, Docker services, and Databricks execution support.

> **Model note:** the checked-in metrics are useful for demonstrating the pipeline, but the reported validation split is highly small and imbalanced. The project must be validated on a larger, representative dataset before production use.

## Highlights

- Reproducible local and Databricks pipeline execution
- PySpark Bronze-to-Gold-style data processing
- Chronological train, validation, and test separation
- 62 engineered features, including deltas, rolling statistics, and cyclic time features
- Logistic Regression, Random Forest, tuned Random Forest, and PyTorch baselines
- Hyperparameter tuning using validation PR-AUC
- MLflow experiment and model tracking
- Random Forest export to ONNX
- ONNX Runtime CPU benchmarking and cross-format prediction consistency checks
- FastAPI inference service with strict feature validation
- Docker Compose orchestration and resumable pipeline checkpoints

## Architecture

```mermaid
flowchart LR
    A["Raw CSV<br/>MetroPT-3"] --> B["PySpark Container"]
    B --> C["Parquet and Processed Splits"]
    C --> D["ML Training Container"]
    D --> E["Joblib / PyTorch Models"]
    D --> F["MLflow Tracking"]
    D --> G["ONNX Export"]
    G --> H["ONNX Runtime API"]
    H --> I["FastAPI Endpoints"]

    J["Databricks"] --> C
    K["Checkpoint and Run Logs"] --> B
    K --> D
```

The master runner provides a centralized workflow and stores run metadata, logs, checkpoints, reports, metrics, and artifacts under `data/pipeline_runs/`.

## Repository Layout

```text
.
├── databricks/                 # Databricks notebooks and workflow
├── pipelines/                  # Pipeline configuration and supporting assets
├── services/
│   ├── pyspark/                # Bronze/Silver/Gold data jobs
│   ├── ml-training/            # Training, evaluation, tuning, MLflow, ONNX
│   └── api/                    # FastAPI + ONNX Runtime inference service
├── data/
│   ├── raw/                    # Source CSV data
│   ├── processed/              # Parquet and feature datasets
│   ├── models/                 # Exported models
│   ├── metrics/                # Experiment and benchmark results
│   └── pipeline_runs/          # Resumable execution artifacts
├── mlflow-data/                # MLflow SQLite database and local artifacts
├── resources/                  # Pipeline resource configuration
├── configs/                    # Local and Databricks configuration
├── docker-compose.yml          # Container orchestration
├── databricks.yml              # Databricks bundle entry point
└── run_pipeline.py             # Master local/Databricks pipeline runner
```

## Pipeline

### Data Processing

| Stage | Implementation | Output |
|---|---|---|
| 1. Ingestion | Raw CSV to Parquet | Structured sensor dataset |
| 2. Inspection | Schema, row count, samples, and null analysis | Dataset profile |
| 3. Validation | Timestamp, data type, duplicate, and value checks | Validation findings |
| 4. Data Quality | Cleaning and quality rules | Clean dataset |
| 5. Time-Series Analysis | Chronological sensor analysis | Time-series profile |
| 6. Time-Series Preparation | Ordering and timestamp preparation | Modeling-ready history |
| 7. Target Creation | Fault label generation | Binary fault target |
| 8. Feature Engineering | Sensor deltas, rolling windows, and calendar features | 62 model features |
| 9. Feature Analysis | Feature and relationship analysis | Feature report |
| 10. Dataset Split | Chronological train/validation/test split | Reproducible dataset partitions |

### Machine Learning

| Stage | Description |
|---|---|
| 11 | Logistic Regression baseline |
| 12 | Random Forest classifier |
| 13 | PyTorch feed-forward neural network |
| 14 | Precision, recall, F1, ROC-AUC, PR-AUC, and confusion matrix evaluation |
| 15 | Random Forest hyperparameter tuning |
| 16 | MLflow parameter, metric, and artifact tracking |
| 17 | Random Forest export to ONNX |
| 18 | ONNX CPU latency, throughput, size, and consistency benchmarking |

## Results

The checked-in validation set contains 35 rows: 34 normal observations and 1 fault observation. Metrics should therefore be interpreted cautiously.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | — | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Random Forest | — | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Tuned Random Forest | — | — | — | — | 1.000 | 1.000 |
| PyTorch Neural Network | 0.971 | 0.000 | 0.000 | 0.000 | 0.059 | 0.030 |

The tuned Random Forest configuration recorded in the repository is:

```text
n_estimators: 80
max_depth: 16
min_samples_leaf: 1
```

### ONNX Benchmark

The exported Random Forest artifact was benchmarked using 36 externally supplied rows and 62 features:

- ONNX model size: approximately 15.4 KB
- Average batch latency: approximately 0.080 ms
- 95th percentile batch latency: approximately 0.098 ms
- Average per-row latency: approximately 0.00222 ms
- Throughput: approximately 272,224 rows/second
- ONNX-to-scikit-learn prediction match rate: 100%

Results are CPU-specific and are intended as a development benchmark, not a production capacity guarantee.

## Docker Services

| Service | Port | Purpose |
|---|---:|---|
| `api` | 8000 | FastAPI inference API |
| `mlflow` | 5000 | MLflow server and tracking UI |
| `pyspark` | — | Spark data-processing container |
| `ml-training` | — | Model training and export container |

## Getting Started

### Prerequisites

- Docker Desktop
- Docker Compose
- At least 4 GB of available memory
- A CSV file stored inside `data/`

For local development without Docker, Python 3.11+ and Java 17+ are useful for running PySpark directly.

### Start the Services

```powershell
docker compose up -d --build
docker compose ps
```

Open:

- API documentation: http://localhost:8000/docs
- API health check: http://localhost:8000/health
- MLflow UI: http://localhost:5000

Stop the stack:

```powershell
docker compose down
```

### Run the Local Pipeline

```powershell
python run_pipeline.py "data/raw/MetroPT3(AirCompressor).csv" --mode local
```

Resume the latest local run:

```powershell
python run_pipeline.py --mode local --resume
```

Resume a named run:

```powershell
python run_pipeline.py --mode local --resume LOCAL_<RUN_ID>
```

Run folders, logs, checkpoints, reports, metrics, and exported artifacts are written below `data/pipeline_runs/local/`.

### Run on Databricks

```powershell
databricks bundle validate
databricks bundle deploy
databricks bundle run vehicle_fault_pipeline
```

The Databricks workflow and notebooks provide a `Bronze → Silver → Gold` implementation. Run identifiers and reports are stored under `data/pipeline_runs/databricks/`.

## API Usage

The API loads `random_forest.onnx` and `random_forest_metadata.json` at startup. It validates that every supplied feature exactly matches the model metadata.

### Health

```powershell
Invoke-RestMethod -Uri "http://localhost:8000/health"
```

### Prediction

The request body must contain a `features` object with the complete ordered feature set expected by the exported model. A validation example is available at:

```text
artifacts/api_validation/swagger_request.json
```

```powershell
$body = Get-Content "artifacts/api_validation/swagger_request.json" -Raw
Invoke-RestMethod `
  -Uri "http://localhost:8000/predict" `
  -Method Post `
  -ContentType "application/json" `
  -Body $body
```

Example response:

```json
{
  "prediction": 0,
  "fault_detected": false,
  "fault_probability": 0.01,
  "feature_count": 62,
  "model": "random_forest.onnx"
}
```

Response values are illustrative and depend on the supplied features and active model.

## Data and Feature Engineering

The project uses the MetroPT-3 air-compressor dataset with sensor fields including pressure, temperature, motor current, compressor state, valve state, reservoir state, and cycle indicators.

Engineered features include:

- Time since the previous reading
- Sensor deltas
- 5-minute rolling mean
- 5-minute rolling standard deviation
- 5-minute rolling minimum
- 5-minute rolling maximum
- Hour and minute
- Day of week
- Cyclic sine/cosine hour encoding

No future window should be used to generate features for a historical prediction.

## Reproducibility

- Use the master runner instead of manually executing stages
- Resume interrupted runs using checkpointed Run IDs
- Keep source CSV files inside `data/`
- Store experiment metrics in `data/metrics/`
- Preserve MLflow state in `mlflow-data/`
- Version model metadata together with ONNX artifacts
- Use chronological splits to reduce temporal leakage

## Current Limitations

- The sample metrics contain very few fault examples
- No production-grade alerting or drift monitoring is implemented
- Cloud deployment is documented as a future roadmap item, not as a currently provisioned infrastructure
- The repository does not currently include a complete CI/CD workflow
- API authentication and authorization are not enabled
- Model performance should be revalidated with additional fault periods and unseen vehicles or operating conditions

## Future Improvements

- Add stronger class imbalance strategies and temporal cross-validation
- Add smoke, integration, and load tests
- Add GitHub Actions or Jenkins CI/CD
- Add schema and data-drift monitoring
- Implement model and feature registries
- Add API authentication, rate limiting, and request tracing
- Deploy to a managed container or Kubernetes environment
- Introduce automatic retraining and model promotion
- Expand notebooks and dataset documentation

## Dataset

This project uses the **MetroPT-3 Air Compressor** dataset. If source data is subject to a license or redistribution restriction, obtain it through the appropriate source and keep large or sensitive artifacts outside version control.

## Contributing

1. Create a feature branch.
2. Make a focused change.
3. Run the relevant pipeline or container checks.
4. Update metrics or documentation when behavior changes.
5. Open a pull request with a clear summary and verification evidence.
