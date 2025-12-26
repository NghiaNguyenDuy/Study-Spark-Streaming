import argparse
import os

from pyspark.sql import SparkSession, functions as F, types as T
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator


FEATURE_COLS = ["temperature", "vibration", "humidity", "pressure", "energy_consumption"]
LABEL_COL = "anomaly_flag"


def build_spark(app_name: str) -> SparkSession:
    return (
        SparkSession.builder
        .appName(app_name)
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )


def main():
    parser = argparse.ArgumentParser(description="Train a simple Spark ML anomaly model and save it.")
    parser.add_argument("--input_csv", required=True, help="Full historical CSV path.")
    parser.add_argument("--model_out", required=True, help="Directory to save Spark PipelineModel.")
    parser.add_argument("--timestamp_col", default="timestamp", help="Timestamp column name.")
    args = parser.parse_args()

    spark = build_spark("train_sparkml_anomaly_model")

    # Read batch
    df = (
        spark.read.option("header", True).option("inferSchema", True).csv(args.input_csv)
    )

    # Basic cleaning / typing
    df = df.withColumn(LABEL_COL, F.col(LABEL_COL).cast("int"))
    for c in FEATURE_COLS:
        df = df.withColumn(c, F.col(c).cast("double"))

    # Optional: parse timestamp if needed
    if args.timestamp_col in df.columns:
        df = df.withColumn(args.timestamp_col, F.to_timestamp(F.col(args.timestamp_col)))

    # Drop nulls in required columns
    df = df.dropna(subset=FEATURE_COLS + [LABEL_COL])

    # Train/test split
    train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)

    # Pipeline: assemble -> scale -> LR
    assembler = VectorAssembler(inputCols=FEATURE_COLS, outputCol="features_raw")
    scaler = StandardScaler(inputCol="features_raw", outputCol="features", withMean=True, withStd=True)
    lr = LogisticRegression(featuresCol="features", labelCol=LABEL_COL, maxIter=50, regParam=0.01)

    pipeline = Pipeline(stages=[assembler, scaler, lr])
    model = pipeline.fit(train_df)

    # Evaluate (AUC)
    pred = model.transform(test_df)
    evaluator = BinaryClassificationEvaluator(labelCol=LABEL_COL, rawPredictionCol="rawPrediction", metricName="areaUnderROC")
    auc = evaluator.evaluate(pred)
    print(f"Test AUC = {auc:.4f}")

    # Save model
    os.makedirs(os.path.dirname(args.model_out), exist_ok=True)
    model.write().overwrite().save(args.model_out)
    print(f"Saved model to: {args.model_out}")

    spark.stop()


if __name__ == "__main__":
    main()
