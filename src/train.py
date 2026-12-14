"""Tune, track, evaluate, and persist the final XGBoost classifier."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict
from xgboost import XGBClassifier

from prepare_data import FEATURE_COLUMNS, TARGET_COLUMN


def train_model(train_path: Path, test_path: Path, model_dir: Path, tracking_db: Path) -> dict[str, float]:
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    X_train, X_test = train[FEATURE_COLUMNS], test[FEATURE_COLUMNS]
    y_train = (train[TARGET_COLUMN] == 0).astype(int)  # fault is the positive class
    y_test = (test[TARGET_COLUMN] == 0).astype(int)

    search_space = {
        "n_estimators": [100, 180, 260],
        "max_depth": [2, 3, 4],
        "learning_rate": [0.03, 0.05, 0.10],
        "min_child_weight": [1, 5, 10],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
        "scale_pos_weight": [1.0, 1.5, 1.7, 2.0],
    }
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    search = RandomizedSearchCV(
        XGBClassifier(objective="binary:logistic", eval_metric="logloss", tree_method="hist", n_jobs=1, random_state=42),
        search_space,
        n_iter=5,
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
        random_state=42,
        refit=True,
    )

    model_dir.mkdir(parents=True, exist_ok=True)
    tracking_db.parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{tracking_db.resolve()}")
    mlflow.set_experiment("Predictive_Maintenance_Final")

    with mlflow.start_run(run_name="xgboost_final") as run:
        search.fit(X_train, y_train)
        best_model = search.best_estimator_
        oof_probability = cross_val_predict(best_model, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
        thresholds = np.linspace(0.10, 0.90, 161)
        oof_scores = [f1_score(y_train, (oof_probability >= threshold).astype(int), average="macro") for threshold in thresholds]
        threshold = float(thresholds[int(np.argmax(oof_scores))])
        test_probability = best_model.predict_proba(X_test)[:, 1]
        test_prediction = (test_probability >= threshold).astype(int)
        metrics = classification_report(y_test, test_prediction, output_dict=True, zero_division=0)
        result = {
            "cv_macro_f1": float(search.best_score_),
            "oof_macro_f1": float(max(oof_scores)),
            "test_macro_f1": float(f1_score(y_test, test_prediction, average="macro")),
            "test_fault_f1": float(metrics["1"]["f1-score"]),
            "test_fault_recall": float(metrics["1"]["recall"]),
            "threshold": threshold,
        }
        mlflow.log_params({"selection_metric": "macro_f1", "fault_label": 0, **{f"best_{k}": str(v) for k, v in search.best_params_.items()}})
        mlflow.log_metrics(result)
        joblib.dump(best_model, model_dir / "best_xgboost.joblib")
        (model_dir / "decision_threshold.json").write_text(json.dumps({"fault_label": 0, "threshold": threshold}, indent=2))
        (model_dir / "metrics.json").write_text(json.dumps(result, indent=2))
        pd.DataFrame(search.cv_results_).to_csv(model_dir / "xgboost_cv_results.csv", index=False)
        mlflow.log_artifact(str(model_dir / "best_xgboost.joblib"))
        mlflow.log_artifact(str(model_dir / "metrics.json"))
        result["run_id"] = run.info.run_id

    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=Path("workflow_artifacts/train.csv"))
    parser.add_argument("--test", type=Path, default=Path("workflow_artifacts/test.csv"))
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--tracking-db", type=Path, default=Path("mlflow.db"))
    args = parser.parse_args()
    train_model(args.train, args.test, args.model_dir, args.tracking_db)


if __name__ == "__main__":
    main()
