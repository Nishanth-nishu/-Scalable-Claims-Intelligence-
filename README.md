# Distributed ML Pipeline (PySpark + MLflow)

🎯 **Target Role**: Optum AI/ML Engineer (MLOps & Data focus)

## Overview
A production-grade machine learning pipeline for healthcare insurance claims prediction. It demonstrates distributed data engineering with PySpark, experiment tracking with MLflow, and model serving with FastAPI. 

## Key Features
- **Distributed ETL**: Large-scale data processing and cleaning using PySpark.
- **ML Feature Pipeline**: Automated feature engineering (encoding, scaling) with Spark MLlib.
- **Experiment Tracking**: Managed model lifecycle and comparison using MLflow.
- **Explainable AI**: Integrated SHAP values for model transparency (critical for healthcare).
- **Data Drift Detection**: Monitoring system to detect distribution changes in incoming data.
- **RESTful Serving**: FastAPI endpoint for real-time risk/charge prediction.

## Tech Stack
- **Data Processing**: PySpark, Pandas
- **AI/ML**: Scikit-Learn, Random Forest/XGBoost
- **MLOps**: MLflow
- **Serving**: FastAPI (Python 3.11)
- **Monitoring**: Evidently AI, SHAP
- **Infrastructure**: Docker, Spark (Local mode), Java 17

## Project Structure
```text
distributed-ml-pipeline/
├── src/
│   ├── data_engineering/    # Spark ETL
│   ├── feature_engineering/ # MLlib Transformers
│   ├── training/           # MLflow experiments
│   ├── serving/            # FastAPI API
│   └── pipeline/           # Orchestration
├── data/
│   └── raw/                # Healthcare datasets
├── Dockerfile              # Spark-ready image
└── docker-compose.yml       # MLflow + API
```

## Getting Started
1. **Prepare Data**:
   - Ensure `data/raw/insurance.csv` is present.
2. **Run Pipeline (Train)**:
   ```bash
   python -m src.pipeline.orchestrator
   ```
3. **Run with Docker**:
   ```bash
   docker-compose up --build
   ```
4. **Access MLflow**: `http://localhost:5000`
5. **Access API**: `http://localhost:8001/docs`


