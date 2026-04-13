"""Configuration management for Project 2."""

from pydantic_settings import BaseSettings
from functools import lru_cache

class Settings(BaseSettings):
    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_experiment_name: str = "healthcare_claims_prediction"
    
    spark_master: str = "local[*]"
    spark_app_name: str = "HealthcareMLPipeline"
    
    api_host: str = "0.0.0.0"
    api_port: int = 8001
    model_path: str = "models/best_model.joblib"
    
    raw_data_path: str = "data/raw/insurance.csv"
    processed_data_path: str = "data/processed/"
    
    log_level: str = "INFO"

    class Config:
        env_file = ".env"

@lru_cache()
def get_settings():
    return Settings()
