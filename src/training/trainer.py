"""Model training and MLflow integration."""

import os
import logging
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib

from src.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

def train_model(df_pandas):
    """
    Train a model using Scikit-Learn (converted from Spark for modeling flexibility in this demo).
    Logs to MLflow.
    """
    # Simple preprocessing in Pandas for the modeling part
    X = df_pandas.drop("charges", axis=1)
    y = df_pandas["charges"]
    
    # One-hot encoding categories
    X = pd.get_dummies(X, columns=["sex", "smoker", "region"])
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)
    
    with mlflow.start_run():
        params = {"n_estimators": 100, "max_depth": 10, "random_state": 42}
        model = RandomForestRegressor(**params)
        model.fit(X_train, y_train)
        
        predictions = model.predict(X_test)
        mse = mean_squared_error(y_test, predictions)
        r2 = r2_score(y_test, predictions)
        
        mlflow.log_params(params)
        mlflow.log_metric("mse", mse)
        mlflow.log_metric("r2", r2)
        
        # Log model
        mlflow.sklearn.log_model(model, "model")
        
        logger.info(f"Model trained. MSE: {mse}, R2: {r2}")
        
        # Save local copy for serving
        os.makedirs(os.path.dirname(settings.model_path), exist_ok=True)
        joblib.dump(model, settings.model_path)
        
        return model, (mse, r2)
import pandas as pd
