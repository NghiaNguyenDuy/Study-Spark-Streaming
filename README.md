# Pipeline Introduction & Architecture
**IoT Streaming Anomaly Detection using Spark Structured Streaming, Spark ML, and Streamlit**

---

## 1. Introduction

This project implements an **end-to-end streaming data analytics pipeline** for detecting **production abnormalities** from IoT sensor data in a smart manufacturing context.

The pipeline is designed to run:
- **Locally on a laptop (WSL)** using Apache Spark
- With **realistic streaming simulation** based on event time
- With **machine learning inference in streaming**
- With **real-time visualization via Streamlit**
- And to be **directly portable to Databricks** for performance and scalability comparison

The primary goal is to demonstrate **production-grade streaming design patterns** rather than only model accuracy.

---

## 2. Design Goals

The pipeline was built with the following goals:

- Simulate **real IoT ingestion** from historical data
- Support **event-time processing**
- Apply **both rule-based and ML-based anomaly detection**
- Enable **continuous streaming inference**
- Provide a **live operational dashboard**
- Allow **fair benchmarking** between local Spark and Databricks

---

## 3. Dataset Overview

The pipeline processes smart manufacturing IoT data with the following structure:

### Core Fields
- `timestamp` – event time (used for windowing)
- `machine_id` – unique machine identifier

### Sensor Measurements
- `temperature`
- `vibration`
- `humidity`
- `pressure`
- `energy_consumption`

### Machine & Risk Indicators
- `machine_status`
- `predicted_remaining_life`
- `downtime_risk`
- `failure_type`

### Labels (if available)
- `anomaly_flag`
- `maintenance_required`

The dataset is treated as **event-time ordered**, not ingestion-time ordered.

---

## 4. High-Level Architecture

![IoT Streaming Anomaly Detection Pipeline Architecture](data/asset/pipeline_architecture.png)


---

## 5. Pipeline Components

### 5.1 Batch Splitter (Streaming Simulation Layer)

- Converts historical CSV data into **micro-batch files**
- Partitions files by **date and hour**
- Names files using **event-time windows**
- Supports delayed file creation to simulate real-time arrival

This enables deterministic, repeatable streaming experiments.

---

### 5.2 Feeder Service

- Continuously scans the batch directory
- Detects newly created files
- Drops files into Spark’s streaming watch directory
- Ensures files are fully written before ingestion

This component emulates **IoT gateways or message brokers** in a lightweight way.

---

### 5.3 Spark Structured Streaming Layer

Two independent streaming jobs run in parallel:

#### a) Rule-Based Analytics
- Uses event-time windows
- Computes rolling mean and standard deviation
- Flags abnormalities using z-score thresholds
- Useful for explainability and baseline comparison

#### b) ML-Based Anomaly Scoring
- Uses a pre-trained **Spark ML PipelineModel**
- Applies inference in streaming via `foreachBatch`
- Produces predictions, probabilities, and batch metrics
- Demonstrates correct ML usage in Spark streaming

---

### 5.4 Output Layer

- Outputs are written in **append-only Parquet format**
- Atomic writes with checkpointing
- Separate folders for:
  - Predictions
  - Metrics (TP/FP/FN/TN, batch duration)

The output layout is **Delta Lake–compatible**, enabling seamless migration to Databricks.

---

### 5.5 Visualization Layer (Streamlit)

- Reads only finalized Parquet files
- Ignores Spark temporary write directories
- Auto-refreshes at configurable intervals
- Displays:
  - Live anomaly rate
  - Per-machine filtering
  - Event-time trends
  - Latest anomaly records
  - Batch-level ML metrics

Streamlit is intentionally decoupled from Spark for stability and resource isolation.

---

## 6. Design Decisions & Rationale

| Decision | Rationale |
|--------|-----------|
| File-based streaming | Simple, portable, Databricks-ready |
| Event-time filenames | Enables realistic late-data scenarios |
| foreachBatch inference | Correct pattern for Spark ML in streaming |
| Separate rule & ML jobs | Easier validation and benchmarking |
| Parquet outputs | Lightweight locally, Delta-compatible |
| No Spark in Streamlit | Avoids driver contention |

---

## 7. Local vs Databricks Alignment

The pipeline mirrors Databricks best practices:

| Local (WSL) | Databricks |
|------------|------------|
| File source | Auto Loader |
| Parquet | Delta Lake |
| Manual metrics | MLflow |
| Streamlit | Databricks Apps / External UI |

Only configuration changes are required to migrate.

---

## 8. Expected Outcomes

- Real-time anomaly detection from simulated IoT streams
- Clear visualization of production abnormalities
- Measurable performance differences between:
  - Local Spark on WSL
  - Databricks optimized runtime
- A production-style reference architecture for manufacturing analytics

---

## 9. Scope & Usage

This pipeline is intended for:
- Learning and experimentation
- Architecture demonstration
- Performance benchmarking
- Portfolio and interview discussions

It is not production-hardened but follows **production-grade design patterns**.
