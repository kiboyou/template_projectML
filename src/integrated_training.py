import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score
import mlflow
import mlflow.sklearn
import joblib
import json
import yaml
import os
from datetime import datetime

def load_params():
    with open('params.yaml', 'r') as f:
        return yaml.safe_load(f)

def train_integrated_model():
    params = load_params()
    model_params = params['model_training']
    
    # Set MLflow experiment
    experiment_name = f"integrated_pipeline_{datetime.now().strftime('%Y%m%d')}"
    mlflow.set_experiment(experiment_name)
    
    with mlflow.start_run():
        # Load data
        data = pd.read_csv('data/processed/dataset.csv')
        X = data.drop('target', axis=1)
        y = data['target']
        
        # Log data info
        mlflow.log_param("dataset_shape", str(data.shape))
        mlflow.log_param("n_features", X.shape[1])
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=model_params['test_size'], 
            random_state=model_params['random_state']
        )
        
        # Log parameters
        for key, value in model_params.items():
            mlflow.log_param(key, value)
        
        # Train model
        model = RandomForestClassifier(
            n_estimators=model_params['n_estimators'],
            random_state=model_params['random_state']
        )
        model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted')
        recall = recall_score(y_test, y_pred, average='weighted')
        
        # Log metrics to MLflow
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        
        # Save model locally (for DVC)
        os.makedirs('models', exist_ok=True)
        joblib.dump(model, 'models/model.pkl')
        
        # Log model to MLflow
        mlflow.sklearn.log_model(
            model, 
            "model",
            registered_model_name="IntegratedRandomForest"
        )
        
        # Save metrics for DVC
        metrics = {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall
        }
        with open('metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2)
        
        print(f"Model trained successfully!")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        
        return model, metrics

if __name__ == "__main__":
    model, metrics = train_integrated_model()