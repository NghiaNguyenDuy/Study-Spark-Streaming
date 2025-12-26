import argparse
import os
import time
from pyspark.sql import SparkSession, functions as F
from pyspark.sql import types as T

from pyspark.ml.pipeline import PipelineModel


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

LABEL_COL = "anomaly_flag"


def build_spark(app_name: str) -> SparkSession:
    return (
        SparkSession.builder
        .appName(app_name)
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )


def compute_batch_metrics(pred_df):
    """
    Compute simple classification metrics if LABEL_COL exists in the micro-batch.
    """
    if LABEL_COL not in pred_df.columns:
        return None

    # Ensure ints
    pdf = pred_df.withColumn("y", F.col(LABEL_COL).cast("int")).withColumn("yhat", F.col("prediction").cast("int"))

    agg = (
        pdf.agg(
            F.sum(F.when((F.col("y") == 1) & (F.col("yhat") == 1), 1).otherwise(0)).alias("tp"),
            F.sum(F.when((F.col("y") == 0) & (F.col("yhat") == 1), 1).otherwise(0)).alias("fp"),
            F.sum(F.when((F.col("y") == 1) & (F.col("yhat") == 0), 1).otherwise(0)).alias("fn"),
            F.sum(F.when((F.col("y") == 0) & (F.col("yhat") == 0), 1).otherwise(0)).alias("tn"),
            F.count(F.lit(1)).alias("n"),
        )
    )

    return agg


def main():
    parser = argparse.ArgumentParser(description="Streaming ML scoring using a saved Spark ML PipelineModel.")
    parser.add_argument("--stream_dir", required=True, help="Directory where micro-batch CSV files arrive.")
    parser.add_argument("--model_path", required=True, help="Saved Spark PipelineModel path.")
    parser.add_argument("--checkpoint_dir", required=True, help="Checkpoint directory for streaming query.")
    parser.add_argument("--pred_out_dir", required=True, help="Output dir for scored predictions (parquet).")
    parser.add_argument("--metrics_out_dir", required=True, help="Output dir for per-batch metrics (parquet).")
    parser.add_argument("--max_files_per_trigger", type=int, default=1, help="Controls ingestion rate.")
    args = parser.parse_args()

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.pred_out_dir, exist_ok=True)
    os.makedirs(args.metrics_out_dir, exist_ok=True)

    spark = build_spark("stream_ml_scoring")
    # spark.sparkContext.setLogLevel("WARN")
    spark.sparkContext.setLogLevel("ERROR")


    model = PipelineModel.load(args.model_path)
    print(f"Loaded model from: {args.model_path}")

    raw = (
    spark.readStream
    .schema(STREAM_SCHEMA)
    .option("header", True)
    .option("maxFilesPerTrigger", args.max_files_per_trigger)
    .csv(args.stream_dir)
    )


    df = raw.withColumn("timestamp", F.to_timestamp("timestamp")).withColumn("machine_id", F.col("machine_id").cast("string"))

    for c in FEATURE_COLS:
        df = df.withColumn(c, F.col(c).cast("double"))

    if LABEL_COL in df.columns:
        df = df.withColumn(LABEL_COL, F.col(LABEL_COL).cast("int"))

    df = df.dropna(subset=["timestamp", "machine_id"] + FEATURE_COLS)

    def foreach_batch_func(batch_df, batch_id: int):
        start_t = time.time()

        # Score with Spark ML pipeline (handles feature assembly + scaling from training script)
        scored = model.transform(batch_df)

        # Keep useful columns (adjust as needed)
        keep_cols = ["timestamp", "machine_id"] + FEATURE_COLS
        if LABEL_COL in scored.columns:
            keep_cols.append(LABEL_COL)
        keep_cols += ["prediction", "probability", "rawPrediction"]

        out_pred = scored.select(*[c for c in keep_cols if c in scored.columns])
        out_pred = out_pred.withColumn("batch_id", F.lit(batch_id)).withColumn("scored_at", F.current_timestamp())

        # Write predictions (append)
        (out_pred.write.mode("append").parquet(args.pred_out_dir))

        # Metrics (if label exists)
        metrics_df = compute_batch_metrics(scored)
        if metrics_df is not None:
            elapsed = time.time() - start_t
            metrics_df = (
                metrics_df
                .withColumn("batch_id", F.lit(batch_id))
                .withColumn("batch_seconds", F.lit(float(elapsed)))
                .withColumn("created_at", F.current_timestamp())
            )
            (metrics_df.write.mode("append").parquet(args.metrics_out_dir))

    query = (
        df.writeStream
        .foreachBatch(foreach_batch_func)
        .option("checkpointLocation", args.checkpoint_dir)
        .start()
    )

    print("Streaming ML scoring started.")
    print("Stop with Ctrl+C.")
    query.awaitTermination()


if __name__ == "__main__":
    main()
