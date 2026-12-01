import yaml
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from sklearn.model_selection import train_test_split

from src.data_loader import load_or_create_data
from src.preprocessing import clean_and_validate, build_preprocessor
from src.feature_engineering import add_domain_features
from src.train import train_model
from src.evaluate import evaluate_model


def run_pipeline():
    with open("config/config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    df = load_or_create_data(cfg["raw_data_path"], cfg["random_state"])
    df = clean_and_validate(df, cfg["cleaned_data_path"])
    df = add_domain_features(df)

    X = df.drop(columns=["target"])
    y = df["target"]

    cat_cols = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
    num_cols = [c for c in X.columns if c not in cat_cols]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg["test_size"], random_state=cfg["random_state"], stratify=y
    )

    preprocessor = build_preprocessor(num_cols, cat_cols)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(cfg["experiment_name"])

    with mlflow.start_run() as run:
        best_model, best_params = train_model(X_train, y_train, preprocessor, cfg)
        metrics = evaluate_model(best_model, X_test, y_test)

        mlflow.log_params(best_params)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(
            sk_model=best_model,
            name="model",
            registered_model_name=cfg["registered_model_name"],
            skops_trusted_types=[
                "numpy.dtype",
                "sklearn.compose._column_transformer._RemainderColsList",
                "sklearn.feature_selection._mutual_info.mutual_info_classif",
            ],
        )

    client = MlflowClient(tracking_uri="sqlite:///mlflow.db")
    versions = client.search_model_versions(f"name='{cfg['registered_model_name']}'")
    latest = max(versions, key=lambda v: int(v.version))
    client.set_registered_model_alias(cfg["registered_model_name"], "Production", latest.version)
    print(f"[MLflow] Promoted version {latest.version} to @Production")


if __name__ == "__main__":
    run_pipeline()