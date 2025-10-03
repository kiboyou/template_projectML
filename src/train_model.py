import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import mlflow
import mlflow.sklearn
import joblib
import os

def train_model():
    # Set MLflow experiment
    mlflow.set_experiment("basic_classification")
    
    with mlflow.start_run():
        # Load data
        data = pd.read_csv('data/raw/synthetic_data.csv')
        X = data.drop('target', axis=1)
        y = data['target']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Train model
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        
        # Predictions
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        # Log parameters
        mlflow.log_param("n_estimators", 100)
        mlflow.log_param("random_state", 42)
        mlflow.log_param("test_size", 0.2)
        
        # Log metrics
        mlflow.log_metric("accuracy", accuracy)
        
        # Save and log model
        os.makedirs('models', exist_ok=True)
        model_path = 'models/random_forest_model.pkl'
        joblib.dump(model, model_path)
        mlflow.sklearn.log_model(model, "model")
        
        print(f"Model accuracy: {accuracy:.4f}")
        print(f"Model saved to: {model_path}")
        
        return model, accuracy

if __name__ == "__main__":
    model, accuracy = train_model()