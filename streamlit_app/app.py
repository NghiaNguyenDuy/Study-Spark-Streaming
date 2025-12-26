import os
import time
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px


PRED_DIR = Path("data/output_predictions/ml_scoring")
METRICS_DIR = Path("data/output_metrics/ml_scoring")

REFRESH_SEC = 30  # dashboard refresh rate


@st.cache_data(ttl=REFRESH_SEC)
def load_parquet_dir(folder: Path, max_rows: int | None = 200_000) -> pd.DataFrame:
    """
    Load all parquet files under a folder into a single pandas dataframe.
    Uses cache with TTL for auto refresh.
    """
    if not folder.exists():
        return pd.DataFrame()

    # files = list(folder.rglob("*.parquet"))
    files = [
    f for f in folder.rglob("*.parquet")
    if "_temporary" not in str(f)
    ]

    if not files:
        return pd.DataFrame()

    # Read all parquet files (works well for small/medium streaming outputs)
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)

    # Optional cap for responsiveness
    if max_rows is not None and len(df) > max_rows:
        df = df.tail(max_rows)

    return df


def main():
    st.set_page_config(page_title="IoT Anomaly Streaming Dashboard", layout="wide")
    st.title("IoT Streaming Anomaly Dashboard (Spark ML + Rule-based optional)")

    st.caption("Reads Spark outputs from local parquet folders and refreshes automatically.")

    # Sidebar controls
    st.sidebar.header("Controls")
    refresh = st.sidebar.toggle("Auto refresh", value=True)
    refresh_sec = st.sidebar.slider("Refresh interval (sec)", 1, 60, REFRESH_SEC)

    # Load data
    pred_df = load_parquet_dir(PRED_DIR)
    metrics_df = load_parquet_dir(METRICS_DIR)

    if pred_df.empty:
        st.warning(f"No prediction output found yet at: {PRED_DIR}. Start streaming + feeder first.")
        st.stop()

    # Basic cleanup
    if "timestamp" in pred_df.columns:
        pred_df["timestamp"] = pd.to_datetime(pred_df["timestamp"], errors="coerce")
    if "scored_at" in pred_df.columns:
        pred_df["scored_at"] = pd.to_datetime(pred_df["scored_at"], errors="coerce")

    # Ensure machine_id as string for UI
    if "machine_id" in pred_df.columns:
        pred_df["machine_id"] = pred_df["machine_id"].astype(str)

    # Sidebar filters
    machines = sorted(pred_df["machine_id"].dropna().unique().tolist()) if "machine_id" in pred_df.columns else []
    selected_machine = st.sidebar.selectbox("Machine", options=["(All)"] + machines)

    threshold = st.sidebar.slider("Prediction threshold", 0.0, 1.0, 0.5, 0.05)

    # Extract probability of class 1 if available (Spark outputs "probability" as vector-like)
    # Depending on parquet writer, this may come as list/array or object.
    # We'll try robustly.
    prob1 = None
    if "probability" in pred_df.columns:
        def get_prob1(x):
            # common: [p0, p1] or DenseVector -> string
            if x is None:
                return None
            if isinstance(x, (list, tuple)) and len(x) >= 2:
                return float(x[1])
            s = str(x)
            # DenseVector([p0, p1]) -> parse
            if "[" in s and "]" in s:
                inside = s[s.find("[")+1:s.find("]")]
                parts = [p.strip() for p in inside.split(",") if p.strip()]
                if len(parts) >= 2:
                    return float(parts[1])
            return None

        pred_df["prob_anomaly"] = pred_df["probability"].apply(get_prob1)
        prob1 = "prob_anomaly"

    # Define anomaly according to chosen threshold
    if prob1:
        pred_df["anomaly_pred_thr"] = (pred_df[prob1].fillna(0.0) >= threshold).astype(int)
    elif "prediction" in pred_df.columns:
        pred_df["anomaly_pred_thr"] = pred_df["prediction"].fillna(0).astype(int)
    else:
        st.error("No 'probability' or 'prediction' column found in prediction output.")
        st.stop()

    # Apply machine filter
    view_df = pred_df.copy()
    if selected_machine != "(All)" and "machine_id" in view_df.columns:
        view_df = view_df[view_df["machine_id"] == selected_machine]

    # KPIs
    col1, col2, col3, col4 = st.columns(4)

    total_rows = len(view_df)
    anomaly_rate = (view_df["anomaly_pred_thr"].mean() * 100) if total_rows > 0 else 0.0
    col1.metric("Rows (view)", f"{total_rows:,}")
    col2.metric("Pred anomaly rate", f"{anomaly_rate:.2f}%")

    if "anomaly_flag" in view_df.columns:
        gt_rate = (view_df["anomaly_flag"].mean() * 100) if total_rows > 0 else 0.0
        col3.metric("GT anomaly rate", f"{gt_rate:.2f}%")
    else:
        col3.metric("GT anomaly rate", "N/A")

    latest_ts = view_df["timestamp"].max() if "timestamp" in view_df.columns else None
    col4.metric("Latest event time", str(latest_ts) if latest_ts is not None else "N/A")

    # Charts
    st.subheader("Live anomaly timeline")
    if "timestamp" in view_df.columns:
        # aggregate by minute
        tmp = view_df.dropna(subset=["timestamp"]).copy()
        tmp["minute"] = tmp["timestamp"].dt.floor("min")
        grp = tmp.groupby("minute", as_index=False)["anomaly_pred_thr"].mean()
        grp["anomaly_rate"] = grp["anomaly_pred_thr"] * 100

        fig = px.line(grp, x="minute", y="anomaly_rate")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No timestamp column found for timeline chart.")

    st.subheader("Latest predicted anomalies")
    anomalies = view_df[view_df["anomaly_pred_thr"] == 1].sort_values(
        by="timestamp" if "timestamp" in view_df.columns else view_df.columns[0],
        ascending=False
    )
    st.dataframe(anomalies.head(50), use_container_width=True)

    # Optional: show batch metrics (tp/fp/fn/tn) if available
    if not metrics_df.empty:
        st.subheader("Per-batch classification metrics (if labels exist)")
        st.dataframe(metrics_df.sort_values("batch_id", ascending=False).head(50), use_container_width=True)

    # auto refresh
    if refresh:
        time.sleep(refresh_sec)
        st.rerun()


if __name__ == "__main__":
    main()
