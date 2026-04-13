"""Orchestrates the end-to-end ML pipeline."""

import logging
from src.data_engineering.ingestion import get_spark_session, ingest_data, clean_data
from src.feature_engineering.transformers import build_feature_pipeline
from src.training.trainer import train_model
from src.config import get_settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
settings = get_settings()

def run_pipeline():
    """Execute ETL, Feature Engineering, and Training."""
    # 1. Start Spark
    spark = get_spark_session()
    
    # 2. Ingest & Clean
    raw_df = ingest_data(spark, settings.raw_data_path)
    cleaned_df = clean_data(raw_df)
    
    # 3. Feature Pipeline (Transformation)
    pipeline = build_feature_pipeline()
    transformed_df = pipeline.fit(cleaned_df).transform(cleaned_df)
    
    # 4. Convert to Pandas for Training (Demo scale)
    # In large scale, we'd use Spark MLlib directly
    training_data = cleaned_df.toPandas()
    
    # 5. Train & Track with MLflow
    model, metrics = train_model(training_data)
    
    logger.info(f"Pipeline completed. Best R2: {metrics[1]}")
    
    spark.stop()

if __name__ == "__main__":
    run_pipeline()
