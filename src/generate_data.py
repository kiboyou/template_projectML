import os

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification


def generate_synthetic_data(n_samples=1000, random_state=42):
    """Generate synthetic classification dataset"""
    X, y = make_classification(
        n_samples=n_samples,
        n_features=10,
        n_informative=5,
        n_redundant=2,
        n_clusters_per_class=1,
        random_state=random_state
    )
    
    # Create DataFrame
    feature_names = [f"feature_{i}" for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=feature_names)
    df['target'] = y
    
    return df

if __name__ == "__main__":
    # Generate data
    data = generate_synthetic_data()
    
    # Save to CSV
    os.makedirs('data/raw', exist_ok=True)
    data.to_csv('data/raw/synthetic_data.csv', index=False)
    print(f"Generated dataset with shape: {data.shape}")