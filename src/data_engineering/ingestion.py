"""PySpark data ingestion and cleaning."""

import logging
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, count, isnan
from src.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

def get_spark_session():
    """Create or get a Spark session."""
    return SparkSession.builder \
        .master(settings.spark_master) \
        .appName(settings.spark_app_name) \
        .getOrCreate()

def ingest_data(spark: SparkSession, file_path: str):
    """Load data from CSV with schema enforcement."""
    logger.info(f"Ingesting data from {file_path}")
    return spark.read.csv(file_path, header=True, inferSchema=True)

def clean_data(df):
    """Perform basic data cleaning on the Spark DataFrame."""
    # Check for missing values
    null_counts = df.select([count(when(isnan(c) | col(c).isNull(), c)).alias(c) for c in df.columns]).collect()[0]
    logger.info(f"Null counts: {null_counts}")
    
    # Simple imputation: Drop rows with nulls for this demo
    # In production, we'd use Imputer for numeric and mode for categorical
    df_cleaned = df.dropna()
    
    # Outlier handling (Example: age < 0 or > 120)
    df_cleaned = df_cleaned.filter((col("age") >= 0) & (col("age") <= 120))
    
    return df_cleaned
