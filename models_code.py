# -*- coding: utf-8 -*-
"""
=============================================================
   AirWise India - Machine Learning Models
   Apache Spark MLlib
=============================================================

4 Models trained:
   1. Random Forest Classifier      -> AQI Category prediction
   2. Decision Tree Classifier      -> AQI Category prediction
   3. Logistic Regression           -> AQI Category prediction
   4. Linear Regression             -> Numerical AQI estimation

All models saved in: models/ folder
"""

# ============================================================
#  STEP 1: Import Libraries
# ============================================================
import os
from pathlib import Path

# Set Hadoop path for Windows (required for Spark)
os.environ["HADOOP_HOME"] = "C:\\hadoop"

from pyspark.sql import SparkSession
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StringIndexer
from pyspark.ml.classification import (
    RandomForestClassifier,
    DecisionTreeClassifier,
    LogisticRegression,
)
from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import (
    MulticlassClassificationEvaluator,
    RegressionEvaluator,
)

# ============================================================
#  STEP 2: Define File Paths
# ============================================================
PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH   = PROJECT_DIR / "data" / "processed" / "aqi_clean.parquet"
MODELS_DIR  = PROJECT_DIR / "models"      # All models saved here
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Input features (pollutant columns used for prediction)
FEATURE_COLS = [
    "PM25", "PM10", "NO", "NO2", "NOx",
    "NH3", "CO", "SO2", "O3",
    "Benzene", "Toluene", "Xylene",
]

# ============================================================
#  STEP 3: Start Apache Spark Session
# ============================================================
spark = (
    SparkSession.builder
    .master("local[*]")
    .appName("AirWiseIndia_ML_Models")
    .config("spark.driver.host", "127.0.0.1")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("ERROR")
print("Spark Session Started.")

# ============================================================
#  STEP 4: Load and Prepare Dataset
# ============================================================
df = spark.read.parquet(str(DATA_PATH))

# Rename PM2.5 column (dot not allowed in column names)
if "PM2.5" in df.columns:
    df = df.withColumnRenamed("PM2.5", "PM25")

# Remove rows with missing values
df = df.dropna(subset=FEATURE_COLS + ["AQI", "AQI_Bucket"])
print("Total clean records:", df.count())

# ============================================================
#  STEP 5: Feature Engineering
# ============================================================

# VectorAssembler: combines all feature columns into one vector
assembler = VectorAssembler(
    inputCols=FEATURE_COLS,
    outputCol="features"
)

# StringIndexer: converts AQI_Bucket (text) to numeric label
# e.g. "Good"->0, "Moderate"->1, "Poor"->2, etc.
label_indexer = StringIndexer(
    inputCol="AQI_Bucket",
    outputCol="label",
    handleInvalid="skip"
)

# ============================================================
#  STEP 6: Split Data into Train and Test Sets (80/20)
# ============================================================
train_data, test_data = df.randomSplit([0.8, 0.2], seed=42)
print("Training records  :", train_data.count())
print("Testing records   :", test_data.count())

# ============================================================
#  MODEL 1: Random Forest Classifier
#  - Builds 100 decision trees and combines their predictions
#  - Best accuracy among classification models (80.72%)
# ============================================================
print("\n--- Training Random Forest ---")
rf_pipeline = Pipeline(stages=[
    assembler,
    label_indexer,
    RandomForestClassifier(
        labelCol="label",
        featuresCol="features",
        numTrees=100,       # Number of trees in the forest
        maxDepth=10,        # Maximum depth of each tree
        seed=42
    )
])
rf_model = rf_pipeline.fit(train_data)
rf_model.write().overwrite().save(str(MODELS_DIR / "random_forest"))
print("Random Forest saved -> models/random_forest")

# Evaluate
rf_preds = rf_model.transform(test_data)
evaluator = MulticlassClassificationEvaluator(
    labelCol="label", predictionCol="prediction", metricName="accuracy"
)
print("Random Forest Accuracy:", round(evaluator.evaluate(rf_preds), 4))

# ============================================================
#  MODEL 2: Decision Tree Classifier
#  - Single tree model, easy to visualize and interpret
#  - Accuracy: 77.54%
# ============================================================
print("\n--- Training Decision Tree ---")
dt_pipeline = Pipeline(stages=[
    assembler,
    label_indexer,
    DecisionTreeClassifier(
        labelCol="label",
        featuresCol="features",
        maxDepth=10,        # Controls tree complexity
        seed=42
    )
])
dt_model = dt_pipeline.fit(train_data)
dt_model.write().overwrite().save(str(MODELS_DIR / "decision_tree"))
print("Decision Tree saved -> models/decision_tree")

dt_preds = dt_model.transform(test_data)
print("Decision Tree Accuracy:", round(evaluator.evaluate(dt_preds), 4))

# ============================================================
#  MODEL 3: Logistic Regression Classifier
#  - Linear model for multi-class classification
#  - Accuracy: 63.20%
# ============================================================
print("\n--- Training Logistic Regression ---")
lr_pipeline = Pipeline(stages=[
    assembler,
    label_indexer,
    LogisticRegression(
        labelCol="label",
        featuresCol="features",
        maxIter=100,        # Maximum training iterations
        regParam=0.1        # Regularization parameter
    )
])
lr_model = lr_pipeline.fit(train_data)
lr_model.write().overwrite().save(str(MODELS_DIR / "logistic_regression"))
print("Logistic Regression saved -> models/logistic_regression")

lr_preds = lr_model.transform(test_data)
print("Logistic Regression Accuracy:", round(evaluator.evaluate(lr_preds), 4))

# ============================================================
#  MODEL 4: Linear Regression
#  - Predicts numerical AQI value (not category)
#  - R2 Score: 0.9128 (91% accuracy)
# ============================================================
print("\n--- Training Linear Regression ---")
linreg_pipeline = Pipeline(stages=[
    assembler,
    LinearRegression(
        labelCol="AQI",         # Predict the AQI number
        featuresCol="features",
        maxIter=100,
        regParam=0.1,
        elasticNetParam=0.0
    )
])
linreg_model = linreg_pipeline.fit(train_data)
linreg_model.write().overwrite().save(str(MODELS_DIR / "linear_regression"))
print("Linear Regression saved -> models/linear_regression")

linreg_preds = linreg_model.transform(test_data)
reg_eval = RegressionEvaluator(labelCol="AQI", predictionCol="prediction")
r2   = reg_eval.setMetricName("r2").evaluate(linreg_preds)
rmse = reg_eval.setMetricName("rmse").evaluate(linreg_preds)
mae  = reg_eval.setMetricName("mae").evaluate(linreg_preds)
print("R2 Score :", round(r2, 4))
print("RMSE     :", round(rmse, 2))
print("MAE      :", round(mae, 2))

# ============================================================
#  FINAL SUMMARY
# ============================================================
print("\n============================================================")
print("   ALL MODELS SAVED SUCCESSFULLY in models/ folder")
print("============================================================")
for item in sorted(MODELS_DIR.iterdir()):
    if item.is_dir():
        print("   [SAVED]  models/" + item.name)

spark.stop()
