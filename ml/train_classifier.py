"""
NeuroCognitive Shift - Machine Learning Classification Script
Trains a Decision Tree classifier to predict cognitive variability state
from behavioral telemetry features.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def train_cognitive_model(df: pd.DataFrame):
    """Trains a Decision Tree classifier to predict cognitive variability state."""
    feature_cols = [
        "mean_reaction_time",
        "error_rate_percentage",
        "reaction_time_variance",
        "distractor_frequency",
    ]
    X = df[feature_cols]
    y = df["cognitive_state_target"]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Feature scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Initialize and train model
    model = DecisionTreeClassifier(max_depth=5, random_state=42)
    model.fit(X_train_scaled, y_train)

    # Evaluate performance
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]

    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    print(f"ROC-AUC Score: {roc_auc_score(y_test, y_prob):.4f}")

    return model, scaler


if __name__ == "__main__":
    # Simulated dataframe demonstrating telemetry metrics
    np.random.seed(42)
    sample_data = pd.DataFrame(
        {
            "mean_reaction_time": np.random.uniform(250, 600, 500),
            "error_rate_percentage": np.random.uniform(0.01, 0.25, 500),
            "reaction_time_variance": np.random.uniform(10, 150, 500),
            "distractor_frequency": np.random.randint(1, 10, 500),
            "cognitive_state_target": np.random.choice([0, 1], size=500, p=[0.7, 0.3]),
        }
    )

    trained_model, fitted_scaler = train_cognitive_model(sample_data)
```[cite: 9, 15]

4. Click **Commit changes** at the top right.

Once `ml/train_classifier.py` is committed, let me know and we'll add `requirements.txt` as the final step!
