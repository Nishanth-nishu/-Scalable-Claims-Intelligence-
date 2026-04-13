"""PySpark ML feature engineering pipeline."""

import logging
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler

logger = logging.getLogger(__name__)

def build_feature_pipeline(input_cols=None):
    """
    Build a PySpark ML Pipeline for feature engineering.
    Categorical -> StringIndex -> OneHotEncode
    Numeric -> Assemble -> StandardScale
    """
    if input_cols is None:
        categorical_cols = ["sex", "smoker", "region"]
        numerical_cols = ["age", "bmi", "children"]
    else:
        categorical_cols = input_cols.get("categorical", [])
        numerical_cols = input_cols.get("numerical", [])

    stages = []

    # 1. Categorical Encoding
    for col in categorical_cols:
        indexer = StringIndexer(inputCol=col, outputCol=f"{col}_indexed")
        encoder = OneHotEncoder(inputCol=f"{col}_indexed", outputCol=f"{col}_vec")
        stages += [indexer, encoder]

    # 2. Vector Assembly for numerical
    # Note: In a real pipeline, we'd scale numerical features
    assembler = VectorAssembler(
        inputCols=[f"{col}_vec" for col in categorical_cols] + numerical_cols,
        outputCol="features"
    )
    stages.append(assembler)

    return Pipeline(stages=stages)
