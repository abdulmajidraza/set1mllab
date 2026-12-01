from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def evaluate_model(model, X_test, y_test) -> dict:
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "f1_score": round(float(f1_score(y_test, preds)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
    }
    print(f"[Evaluate] Metrics: {metrics}")
    return metrics