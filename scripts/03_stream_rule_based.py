import argparse
import os
from pyspark.sql import types as T

from pyspark.sql import SparkSession, functions as F


FEATURE_COLS = ["temperature", "vibration", "humidity", "pressure", "energy_consumption"]
STREAM_SCHEMA = T.StructType([
    T.StructField("timestamp", T.StringType(), True),
    T.StructField("machine_id", T.IntegerType(), True),

    T.StructField("temperature", T.DoubleType(), True),
    T.StructField("vibration", T.DoubleType(), True),
    T.StructField("humidity", T.DoubleType(), True),
    T.StructField("pressure", T.DoubleType(), True),
    T.StructField("energy_consumption", T.DoubleType(), True),

    T.StructField("machine_status", T.IntegerType(), True),
    T.StructField("anomaly_flag", T.IntegerType(), True),
    T.StructField("predicted_remaining_life", T.IntegerType(), True),

    T.StructField("failure_type", T.StringType(), True),
    T.StructField("downtime_risk", T.DoubleType(), True),
    T.StructField("maintenance_required", T.IntegerType(), True),
])


def build_spark(app_name: str) -> SparkSession:
    return (
        SparkSession.builder
        .appName(app_name)
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )


def main():
    parser = argparse.ArgumentParser(description="Rule-based anomaly detection in Structured Streaming.")
    parser.add_argument("--stream_dir", required=True, help="Directory where micro-batch CSV files arrive.")
    parser.add_argument("--checkpoint_dir", required=True, help="Checkpoint directory.")
    parser.add_argument("--out_dir", required=True, help="Output directory for rule-based results (parquet).")
    parser.add_argument("--max_files_per_trigger", type=int, default=1, help="Controls ingestion rate.")
    parser.add_argument("--window_duration", default="5 minutes", help="Aggregation window duration.")
    parser.add_argument("--slide_duration", default="1 minute", help="Slide duration.")
    parser.add_argument("--z_threshold", type=float, default=3.0, help="Z-score threshold for abnormal.")
    args = parser.parse_args()

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

    spark = build_spark("stream_rule_based_detection")
    spark.sparkContext.setLogLevel("WARN")

    # Schema inference for streaming CSV is tricky; simplest skeleton uses inferSchema=False (strings),
    # then cast. For production, define an explicit schema.
    raw = (
    spark.readStream
    .schema(STREAM_SCHEMA)
    .option("header", True)
    .option("maxFilesPerTrigger", args.max_files_per_trigger)
    .csv(args.stream_dir)
    )
    df = raw

    # Cast types
    df = df.withColumn("timestamp", F.to_timestamp("timestamp"))
    df = df.withColumn("machine_id", F.col("machine_id").cast("string"))
    for c in FEATURE_COLS:
        df = df.withColumn(c, F.col(c).cast("double"))

    df = df.dropna(subset=["timestamp", "machine_id"] + FEATURE_COLS)

    # Compute rolling stats per machine in time window
    agg = (
        df.groupBy(
            "machine_id",
            F.window(F.col("timestamp"), args.window_duration, args.slide_duration).alias("w")
        )
        .agg(
            *[F.avg(c).alias(f"{c}_mean") for c in FEATURE_COLS],
            *[F.stddev_pop(c).alias(f"{c}_std") for c in FEATURE_COLS],
        )
    )

    # Join stats back to events by matching machine_id and window(timestamp)
    with_window = df.withColumn("w", F.window(F.col("timestamp"), args.window_duration, args.slide_duration))

    joined = with_window.join(agg, on=["machine_id", "w"], how="left")

    # Compute z-scores (safe std)
    zcols = []
    for c in FEATURE_COLS:
        std_col = F.when(F.col(f"{c}_std") <= 1e-9, F.lit(None)).otherwise(F.col(f"{c}_std"))
        z = (F.col(c) - F.col(f"{c}_mean")) / std_col
        z_name = f"{c}_z"
        joined = joined.withColumn(z_name, z)
        zcols.append(z_name)

    # Rule: abnormal if ANY sensor z-score exceeds threshold
    conds = [F.abs(F.col(z)) >= F.lit(args.z_threshold) for z in zcols]
    abnormal = conds[0]
    for cnd in conds[1:]:
        abnormal = abnormal | cnd

    out = (
        joined
        .withColumn("abnormal_rule", F.when(abnormal, F.lit(1)).otherwise(F.lit(0)))
        .withColumn("window_start", F.col("w.start"))
        .withColumn("window_end", F.col("w.end"))
        .drop("w")
    )

    query = (
        out.writeStream
        .format("parquet")
        .option("path", args.out_dir)
        .option("checkpointLocation", args.checkpoint_dir)
        .outputMode("append")
        .start()
    )

    print("Streaming rule-based detection started.")
    print("Stop with Ctrl+C.")
    query.awaitTermination()


if __name__ == "__main__":
    main()
