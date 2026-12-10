
import yaml
import mlflow
import time
import itertools
import joblib

from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.base import clone

from src.data.ingestion import get_data
from src.preprocessing.scaling import preprocessor


# Load parameters
with open("params.yaml", "r") as file:
    params = yaml.safe_load(file)


# Load data
input_path = Path("data/processed/metro_final_data.csv")
data = get_data(input_path)


# Prepare features
X = data.drop(
    columns=["timestamp", "Unnamed: 0", "Unnamed: 0.1"],
    errors="ignore"
)


# Chronological split
split_index = int(len(X) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]


# Define parameter combinations
configurations = itertools.product(
    params["isolation_forest"]["n_estimators"],
    params["isolation_forest"]["max_samples"],
    params["isolation_forest"]["max_features"],
    params["isolation_forest"]["contamination"]
)


# MLflow experiment
mlflow.set_experiment("isolation_forest_tuning")


# Best model variables
best_model = None
best_preprocessor = None
best_params = None
best_score = float("inf")

model_path = Path("models/best_isolation_forest.pkl")
model_path.parent.mkdir(parents=True, exist_ok=True)


# Start tuning
for n_estimators, max_samples, max_features, contamination in configurations:

    with mlflow.start_run():

        start_time = time.time()

        # Create a fresh preprocessor for each experiment
        current_preprocessor = clone(preprocessor)

        X_train_processed = current_preprocessor.fit_transform(X_train)
        X_test_processed = current_preprocessor.transform(X_test)

        # Create Isolation Forest
        model = IsolationForest(
            n_estimators=n_estimators,
            max_samples=max_samples,
            max_features=max_features,
            contamination=contamination,
            random_state=params["random_state"],
            n_jobs=-1
        )

        # Train model
        model.fit(X_train_processed)

        # Predict anomalies
        predictions = model.predict(X_test_processed)

        execution_time = time.time() - start_time

        # Calculate metrics
        anomaly_count = (predictions == -1).sum()
        anomaly_rate = (predictions == -1).mean() * 100

        # Log parameters
        mlflow.log_params({
            "n_estimators": n_estimators,
            "max_samples": max_samples,
            "max_features": max_features,
            "contamination": contamination,
            "random_state": params["random_state"]
        })

        # Log metrics
        mlflow.log_metrics({
            "anomaly_count": int(anomaly_count),
            "anomaly_rate": float(anomaly_rate),
            "execution_time": execution_time
        })

        print("\n-----------------------------")
        print(f"n_estimators: {n_estimators}")
        print(f"max_samples: {max_samples}")
        print(f"max_features: {max_features}")
        print(f"contamination: {contamination}")
        print(f"Anomaly Count: {anomaly_count}")
        print(f"Anomaly Rate: {anomaly_rate:.2f}%")
        print(f"Execution Time: {execution_time:.2f}s")

        # Temporary selection rule:
        # Keep models with anomaly rates between 0.5% and 5%.
        # Among them, choose the fastest.
        if 0.5 <= anomaly_rate <= 5.0 and execution_time < best_score:

            best_score = execution_time
            best_model = model
            best_preprocessor = current_preprocessor

            best_params = {
                "n_estimators": n_estimators,
                "max_samples": max_samples,
                "max_features": max_features,
                "contamination": contamination
            }

            # Save best model and fitted preprocessor
            joblib.dump(
                {
                    "model": best_model,
                    "preprocessor": best_preprocessor,
                    "params": best_params
                },
                model_path
            )

            print("New best model saved!")


# Final result
if best_model is not None:

    print("\n=============================")
    print("BEST MODEL")
    print("=============================")
    print("Parameters:", best_params)
    print("Selection execution time:", best_score)
    print("Saved at:", model_path)

else:
    print("\nNo model met the selection criteria.")
