import pandas as pd
import great_expectations as gx
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def clean_and_validate(df: pd.DataFrame, cleaned_path: str) -> pd.DataFrame:
    df = df.drop_duplicates().copy()
    for col in df.columns:
        df[col] = df[col].fillna(df[col].median())

    # Great Expectations validation
    context = gx.get_context(mode="ephemeral")
    ds = context.data_sources.add_pandas("heart_ds")
    asset = ds.add_dataframe_asset("heart_asset")
    batch = asset.build_batch_request(options={"dataframe": df})
    validator = context.get_validator(batch_request=batch)

    validator.expect_column_to_exist("age")
    validator.expect_column_to_exist("trestbps")
    validator.expect_column_to_exist("target")
    validator.expect_column_values_to_be_between("age", min_value=1, max_value=120)
    validator.expect_column_values_to_be_between("trestbps", min_value=50, max_value=260)
    validator.expect_column_values_to_be_in_set("target", [0, 1])

    res = validator.validate()
    print(f"[Great Expectations] Validation Success: {res.success}")
    assert res.success, "Data validation failed!"

    df.to_csv(cleaned_path, index=False)
    return df


def build_preprocessor(num_cols, cat_cols) -> ColumnTransformer:
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])