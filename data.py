import pandas as pd

def load_data():
    """Load dataset yang sudah diproses dari CSV."""
    X_train = pd.read_csv("X_train.csv")
    X_test = pd.read_csv("X_test.csv")
    y_train = pd.read_csv("y_train.csv").values.ravel()
    y_test = pd.read_csv("y_test.csv").values.ravel()
    return X_train, X_test, y_train, y_test
