from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel
from pyspark.sql import functions as F

spark = (
    SparkSession.builder
    .master("local[1]")
    .appName("AirWiseSavedModelPredictionTest")
    .config("spark.hadoop.fs.defaultFS", "file:///")
    .config("spark.driver.host", "127.0.0.1")
    .config("spark.driver.bindAddress", "127.0.0.1")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

features = [
    "PM25", "PM10", "NO", "NO2", "NOx",
    "NH3", "CO", "SO2", "O3",
    "Benzene", "Toluene", "Xylene"
]

df = spark.read.parquet("data/processed/aqi_clean.parquet")
df = df.withColumnRenamed("PM2.5", "PM25")

# Select one complete sample record
sample = df.dropna(subset=features + ["AQI", "AQI_Bucket"]).limit(1)

print("\nSAMPLE INPUT:")
sample.select(
    *features, "AQI", "AQI_Bucket"
).show(truncate=False)

models = [
    "random_forest",
    "decision_tree",
    "logistic_regression",
    "linear_regression"
]

print("\nSAVED MODEL PREDICTION TEST")

for name in models:
    print(f"\nTesting {name}...")
    try:
        model = PipelineModel.load(f"models/{name}")
        result = model.transform(sample)

        if name == "linear_regression":
            result.select(
                "AQI",
                F.round("prediction", 2).alias("predicted_AQI")
            ).show(truncate=False)
        else:
            result.select(
                "AQI_Bucket",
                "prediction",
                "probability"
            ).show(truncate=False)

        print(f"SUCCESS: {name} generated prediction")

    except Exception as e:
        print(f"FAILED: {name}")
        print(type(e).__name__, str(e)[:1000])

spark.stop()
print("\nALL MODEL PREDICTION TESTS COMPLETED")
