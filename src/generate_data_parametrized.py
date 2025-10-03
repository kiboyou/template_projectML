import pandas as pd
import numpy as np
from sklearn.datasets import make_classification
import os
import yaml

def load_params():
    with open('params.yaml', 'r') as f:
        return yaml.safe_load(f)

def generate_synthetic_data():
    params = load_params()
    data_params = params['data_generation']
    
    X, y = make_classification(
        n_samples=data_params['n_samples'],
        n_features=data_params['n_features'],
        n_informative=5,
        n_redundant=2,
        random_state=data_params['random_state']
    )
    
    feature_names = [f"feature_{i}" for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=feature_names)
    df['target'] = y
    
    return df

if __name__ == "__main__":
    data = generate_synthetic_data()
    os.makedirs('data/processed', exist_ok=True)
    data.to_csv('data/processed/dataset.csv', index=False)
    print(f"Generated dataset with shape: {data.shape}")