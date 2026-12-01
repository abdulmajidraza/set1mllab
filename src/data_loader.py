import os
import numpy as np
import pandas as pd


def load_or_create_data(csv_path: str, random_state: int = 42) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        rng = np.random.default_rng(random_state)
        n = 300
        df = pd.DataFrame({
            "age": rng.integers(29, 77, size=n),
            "sex": rng.integers(0, 2, size=n),
            "cp": rng.integers(0, 4, size=n),
            "trestbps": rng.integers(94, 200, size=n),
            "chol": rng.integers(126, 400, size=n),
            "fbs": rng.integers(0, 2, size=n),
            "restecg": rng.integers(0, 3, size=n),
            "thalach": rng.integers(71, 202, size=n),
            "exang": rng.integers(0, 2, size=n),
            "oldpeak": np.round(rng.uniform(0.0, 6.2, size=n), 1),
            "slope": rng.integers(0, 3, size=n),
            "ca": rng.integers(0, 4, size=n),
            "thal": rng.integers(1, 4, size=n),
            "target": rng.integers(0, 2, size=n),
        })
        df.to_csv(csv_path, index=False)
    df = pd.read_csv(csv_path)
    print(f"[Data Loader] Shape: {df.shape}\n{df.dtypes}\n")
    return df