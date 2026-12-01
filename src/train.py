import joblib
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline


def train_model(X_train, y_train, preprocessor, cfg: dict):
    pipe = Pipeline([
        ("prep", preprocessor),
        ("select", SelectKBest(score_func=mutual_info_classif, k=cfg["top_k_features"])),
        ("clf", LogisticRegression(max_iter=1000, random_state=cfg["random_state"])),
    ])
    grid = GridSearchCV(
        pipe,
        param_grid=cfg["param_grid"],
        cv=3,
        scoring="roc_auc",
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    joblib.dump(grid.best_estimator_, cfg["model_path"])
    print(f"[Train] Best Params: {grid.best_params_}")
    return grid.best_estimator_, grid.best_params_