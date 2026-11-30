"""
NeuroCognitive Shift - Big Data Scaling & ETL Pipeline (PySpark)
Cleans high-frequency behavioral telemetry, computes 50-trial rolling metrics,
and exports structured Parquet files for downstream ML training.
"""

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window


def run_telemetry_etl(input_path: str, output_path: str) -> None:
    spark = (
        SparkSession.builder.appName("NeuroCognitiveShift_Telemetry_ETL")
        .getOrCreate()
    )

    # 1. Load raw behavioral telemetry
    raw_df = spark.read.option("header", True).option("inferSchema", True).csv(input_path)

    # 2. Data Cleansing: Filter erroneous outliers (e.g., accidental misclicks < 100ms)
    cleaned_df = raw_df.filter(
        (F.col("reaction_time_ms").isNotNull())
        & (F.col("reaction_time_ms") >= 100.0)
        & (F.col("error_flag").isNotNull())
    )

    # 3. Aggregation Windows: Rolling metrics across sequential blocks of 50 trials
    trial_window = (
        Window.partitionBy("session_id")
        .orderBy("log_id")
        .rowsBetween(-49, 0)
    )

    features_df = (
        cleaned_df.withColumn("error_numeric", F.col("error_flag").cast("double"))
        .withColumn("mean_reaction_time", F.avg("reaction_time_ms").over(trial_window))
        .withColumn("reaction_time_variance", F.variance("reaction_time_ms").over(trial_window))
        .withColumn("error_rate_percentage", F.avg("error_numeric").over(trial_window))
        .drop("error_numeric")
    )

    # 4. Output Generation: Export clean, structured Parquet files
    features_df.write.mode("overwrite").parquet(output_path)

    spark.stop()


if __name__ == "__main__":
    run_telemetry_etl(
        input_path="data/raw/telemetry_logs.csv",
        output_path="data/processed/telemetry_features.parquet",
    )
```[cite: 16]

4. Click **Commit changes** at the top right.

Once `etl/spark_etl.py` is committed, let me know and we'll add `ml/train_classifier.py` next!
