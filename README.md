# NeuroCognitive Shift: A Predictive Pipeline for Assessing Cognitive Variability in Behavioral Telemetry

An end-to-end data engineering and machine learning pipeline designed to ingest high-frequency behavioral telemetry, model it in a normalized relational database, scale processing with PySpark, and classify cognitive variability states.

## Pipeline Components
- **SQL Schema (`sql/schema.sql`)**: Normalized tables for `participants`, `trial_sessions`, and `telemetry_logs` with primary/foreign keys, cascading deletes, reaction-time check constraints, and indexes.
- **PySpark ETL (`etl/spark_etl.py`)**: Filters erroneous sub-100ms reaction-time outliers across 500,000+ rows, computes 50-trial rolling averages and variance via window functions, and exports structured Parquet output.
- **Machine Learning (`ml/train_classifier.py`)**: Trains a `DecisionTreeClassifier` (`max_depth=5`) with `StandardScaler`, stratified train/test split, classification report, and ROC-AUC score.
