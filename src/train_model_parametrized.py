import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import json
import yaml
import os

def load_params():
    with open('params.yaml', 'r') as f:
        return yaml.safe_load(f)

def train_model():
    params = load_params()
    model_params = params['model_training']
    
    # Load data
    data = pd.read_csv('data/processed/dataset.csv')
    X = data.drop('target', axis=1)
    y = data['target']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=model_params['test_size'], 
        random_state=model_params['random_state']
    )
    
    # Train model
    model = RandomForestClassifier(
        n_estimators=model_params['n_estimators'],
        random_state=model_params['random_state']
    )
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    # Save model
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/model.pkl')
    
    # Save metrics
    metrics = {"accuracy": accuracy}
    with open('metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"Model accuracy: {accuracy:.4f}")

if __name__ == "__main__":
    train_model()