import pandas as pd
import numpy as np

def load_iris_data():
    """Load and return the iris dataset"""
    from sklearn.datasets import load_iris
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df['target'] = iris.target
    return df, iris.target_names

if __name__ == "__main__":
    data, target_names = load_iris_data()
    print(f"Dataset shape: {data.shape}")
    print(f"Target names: {target_names}")