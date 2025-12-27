import argparse
from pathlib import Path

from pyspark.sql import SparkSession, functions as F


def safe_div(numer, denom):
    return F.when(denom == 0, F.lit(None)).otherwise(numer / denom)


def main():
    p = argparse.ArgumentParser(description="Summarize ML scoring performance after streaming run.")
    p.add_argument("--metrics_dir", required=True, help="Parquet dir produced by 04_stream_ml_scoring.py (metrics_out_dir).")
    p.add_argument("--out_dir", default="data/asset/final_report", help="Output folder for report parquet/csv.")
    args = p.parse_args()

    spark = (
        SparkSession.builder
        .appName("final_performance_report")
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    metrics_dir = Path(args.metrics_dir)
    if not metrics_dir.exists():
        raise FileNotFoundError(f"metrics_dir not found: {metrics_dir}")

    df = spark.read.parquet(str(metrics_dir))

    # Expected schema from your code:
    # tp, fp, fn, tn, n, batch_id, batch_seconds, created_at
    required = {"tp", "fp", "fn", "tn", "n", "batch_id", "batch_seconds"}
    missing = sorted(list(required - set(df.columns)))
    if missing:
        raise ValueError(f"Missing columns in metrics parquet: {missing}. Found: {df.columns}")

    # ---------- Global confusion matrix ----------
    g = df.agg(
        F.sum("tp").alias("tp"),
        F.sum("fp").alias("fp"),
        F.sum("tn").alias("tn"),
        F.sum("fn").alias("fn"),
        F.sum("n").alias("n_rows"),
        F.sum("batch_seconds").alias("total_batch_seconds"),
        F.avg("batch_seconds").alias("avg_batch_seconds"),
        F.max("batch_seconds").alias("max_batch_seconds"),
        F.count("*").alias("num_batches"),
    )

    # ---------- Global classification metrics ----------
    g = (
        g.withColumn("accuracy", safe_div(F.col("tp") + F.col("tn"),
                                         F.col("tp") + F.col("tn") + F.col("fp") + F.col("fn")))
         .withColumn("precision", safe_div(F.col("tp"), F.col("tp") + F.col("fp")))
         .withColumn("recall", safe_div(F.col("tp"), F.col("tp") + F.col("fn")))
         .withColumn("f1", safe_div(2 * F.col("precision") * F.col("recall"),
                                   F.col("precision") + F.col("recall")))
         .withColumn("throughput_rows_per_sec", safe_div(F.col("n_rows"), F.col("total_batch_seconds")))
    )

    print("\n===== FINAL (GLOBAL) MODEL PERFORMANCE =====")
    g.show(truncate=False)

    # ---------- Slowest batches (for debugging) ----------
    slow = (
        df.select("batch_id", "n", "tp", "fp", "fn", "tn", "batch_seconds", "created_at")
          .orderBy(F.col("batch_seconds").desc())
          .limit(20)
    )
    print("\n===== TOP 20 SLOWEST BATCHES =====")
    slow.show(truncate=False)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save parquet outputs
    g.write.mode("overwrite").parquet(str(out_dir / "global_metrics_parquet"))
    slow.write.mode("overwrite").parquet(str(out_dir / "slowest_batches_parquet"))

    # Also save CSV (Spark will output as a folder containing part file)
    g.coalesce(1).write.mode("overwrite").option("header", True).csv(str(out_dir / "global_metrics_csv"))
    slow.coalesce(1).write.mode("overwrite").option("header", True).csv(str(out_dir / "slowest_batches_csv"))

    print(f"\nSaved report to: {out_dir}")
    print("- global_metrics_csv/ (contains a part-*.csv)")
    print("- slowest_batches_csv/ (contains a part-*.csv)")

    spark.stop()


if __name__ == "__main__":
    main()
