import pandas as pd


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["BP_Age_Ratio"] = df["trestbps"] / (df["age"] + 1e-5)
    df["Chol_Age_Ratio"] = df["chol"] / (df["age"] + 1e-5)
    return df