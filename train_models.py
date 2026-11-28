# -*- coding: utf-8 -*-
"""
AirWise India - Model Training Script
Trains 4 Spark MLlib models and saves them to the models/ folder:
  - models/random_forest
  - models/decision_tree
  - models/logistic_regression
  - models/linear_regression

Also saves metrics to outputs/metrics/

Run from the project root:
    python train_models.py
"""

import csv
import json
import os
from pathlib import Path

# --- Fix for Windows: set HADOOP_HOME so Spark finds winutils.exe ---
os.environ["HADOOP_HOME"] = "C:\\hadoop"
os.environ["PATH"] = "C:\\hadoop\\bin;" + os.environ.get("PATH", "")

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

# --- Paths ---
PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH   = PROJECT_DIR / "data" / "processed" / "aqi_clean.parquet"
MODELS_DIR  = PROJECT_DIR / "models"
METRICS_DIR = PROJECT_DIR / "outputs" / "metrics"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_COLS = [
    "PM25", "PM10", "NO", "NO2", "NOx",
    "NH3", "CO", "SO2", "O3",
    "Benzene", "Toluene", "Xylene",
]

# --- Spark Session ---
print("\n[1/6] Starting Spark session...")
spark = (
    SparkSession.builder
    .master("local[*]")
    .appName("AirWiseIndiaTraining")
    .config("spark.hadoop.fs.defaultFS", "file:///")
    .config("spark.driver.host", "127.0.0.1")
    .config("spark.driver.bindAddress", "127.0.0.1")
    .config("spark.driver.memory", "2g")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("ERROR")
print("    Spark ready.")

# --- Load Data ---
print("\n[2/6] Loading data from: " + str(DATA_PATH))
df = spark.read.parquet(str(DATA_PATH))

if "PM2.5" in df.columns:
    df = df.withColumnRenamed("PM2.5", "PM25")

df = df.dropna(subset=FEATURE_COLS + ["AQI", "AQI_Bucket"])
total = df.count()
print("    Loaded " + str(total) + " clean records.")

# --- Feature Assembler ---
assembler = VectorAssembler(inputCols=FEATURE_COLS, outputCol="features")

# --- Train / Test Split ---
print("\n[3/6] Splitting data 80% train / 20% test...")
train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)
print("    Train: " + str(train_df.count()) + "  |  Test: " + str(test_df.count()))

# --- Label Indexer for classification ---
label_indexer = StringIndexer(
    inputCol="AQI_Bucket",
    outputCol="label",
    handleInvalid="skip",
)

clf_acc = MulticlassClassificationEvaluator(
    labelCol="label", predictionCol="prediction", metricName="accuracy"
)
clf_f1w = MulticlassClassificationEvaluator(
    labelCol="label", predictionCol="prediction", metricName="weightedRecall"
)
clf_f1m = MulticlassClassificationEvaluator(
    labelCol="label", predictionCol="prediction", metricName="f1"
)

comparison_rows = []

def train_classifier(name, estimator):
    print("\n    Training " + name + "...")
    pipeline = Pipeline(stages=[assembler, label_indexer, estimator])
    model    = pipeline.fit(train_df)

    save_path = str(MODELS_DIR / name)
    model.write().overwrite().save(save_path)
    print("    Saved -> models/" + name)

    preds = model.transform(test_df)
    acc = clf_acc.evaluate(preds)
    f1w = clf_f1w.evaluate(preds)
    f1m = clf_f1m.evaluate(preds)
    print("    Accuracy=" + str(round(acc, 4)) +
          "  weighted-F1=" + str(round(f1w, 4)) +
          "  macro-F1=" + str(round(f1m, 4)))
    return {"model": name, "accuracy": acc, "weighted_f1": f1w, "macro_f1": f1m}


# === Classification Models ===
print("\n[4/6] Training classification models...")

comparison_rows.append(
    train_classifier(
        "random_forest",
        RandomForestClassifier(
            labelCol="label", featuresCol="features",
            numTrees=100, maxDepth=10, seed=42,
        ),
    )
)

comparison_rows.append(
    train_classifier(
        "decision_tree",
        DecisionTreeClassifier(
            labelCol="label", featuresCol="features",
            maxDepth=10, seed=42,
        ),
    )
)

comparison_rows.append(
    train_classifier(
        "logistic_regression",
        LogisticRegression(
            labelCol="label", featuresCol="features",
            maxIter=100, regParam=0.1,
        ),
    )
)

# Save classification comparison CSV
csv_path = METRICS_DIR / "model_comparison.csv"
with open(str(csv_path), "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["model", "accuracy", "weighted_f1", "macro_f1"])
    writer.writeheader()
    writer.writerows(comparison_rows)
print("\n    Classification metrics saved -> outputs/metrics/model_comparison.csv")

# === Regression Model ===
print("\n[5/6] Training linear_regression...")

lr_pipeline = Pipeline(stages=[
    assembler,
    LinearRegression(
        labelCol="AQI", featuresCol="features",
        maxIter=100, regParam=0.1, elasticNetParam=0.0,
    ),
])
lr_model = lr_pipeline.fit(train_df)

lr_save = str(MODELS_DIR / "linear_regression")
lr_model.write().overwrite().save(lr_save)
print("    Saved -> models/linear_regression")

lr_preds = lr_model.transform(test_df)
reg_eval = RegressionEvaluator(labelCol="AQI", predictionCol="prediction")
rmse = reg_eval.setMetricName("rmse").evaluate(lr_preds)
mae  = reg_eval.setMetricName("mae").evaluate(lr_preds)
r2   = reg_eval.setMetricName("r2").evaluate(lr_preds)
print("    R2=" + str(round(r2, 4)) +
      "  RMSE=" + str(round(rmse, 2)) +
      "  MAE=" + str(round(mae, 2)))

lr_metrics = {"r2": r2, "rmse": rmse, "mae": mae}
json_path  = METRICS_DIR / "linear_regression.json"
with open(str(json_path), "w", encoding="utf-8") as f:
    json.dump(lr_metrics, f, indent=2)
print("    Regression metrics saved -> outputs/metrics/linear_regression.json")

# --- Final Summary ---
print("\n[6/6] All done! Models saved in models/ folder:")
for item in sorted(MODELS_DIR.iterdir()):
    if item.is_dir():
        print("    [OK]  models/" + item.name)

spark.stop()
print("\nTraining complete!")
