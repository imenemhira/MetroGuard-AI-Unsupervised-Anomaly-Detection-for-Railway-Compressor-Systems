from src.data.ingestion import get_data
import mlflow
import numpy as np
from pathlib import Path
from src.preprocessing.scaling import preprocessor
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.pipeline import Pipeline
input_path=Path('data/processed/metro_final_data.csv')
data=get_data(input_path)
X = data.drop(columns=["timestamp"])
mlflow.search_experiments('baseline_anomaly_detection')
split_index=int(len(X)*0.8)
X_train=X.iloc[:split_index]
X_test=X.iloc[split_index:]
print("Missing values by feature:")
print(X_train.isnull().sum())

print("\nInfinite values by feature:")
print(np.isinf(X_train.select_dtypes(include="number")).sum())

print("\nColumns in X_train:")
print(X_train.columns.tolist())
models={
    'Isolation Forest':Pipeline([('preprocessor',preprocessor),('model',IsolationForest(random_state=42))]),
    
}
for name, pipeline in models.items():
    with mlflow.start_run(run_name=name):
        pipeline.fit(X_train)
        predictions=pipeline.predict(X_test)
        anomaly_count=(predictions==-1).sum()
        anomaly_rate=(predictions==-1).mean()*100
        mlflow.log_metric('anomaly_count',int(anomaly_count))
        mlflow.log_metric('anomaly_rate',int(anomaly_rate))





