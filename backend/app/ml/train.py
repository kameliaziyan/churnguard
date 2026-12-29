"""Train, evaluate and save the churn model."""

import hashlib
import json
from datetime import UTC, datetime

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db import get_engine
from app.errors import NotReadyError
from app.ml.features import to_model_input
from app.ml.predict import RISK_THRESHOLDS, Prediction, save_predictions, score_customers
from app.models import CustomerFeatures

FOLDS = 5
MODEL_PARAMS = {
    "n_estimators": 300,
    "min_samples_leaf": 8,  # avoids memorising single customers
    "class_weight": "balanced",  # churn is rare
    "random_state": 42,
}


def train() -> dict:
    with Session(get_engine()) as session:
        data = load_training_data(session)
        X = to_model_input(data)
        y = data["churned_next_60d"].astype(int)

        # the metrics come from cross-validation, the final model learns from all rows
        metrics = cross_validate(X, y, customer_ids=data["customer_id"])
        model = new_model().fit(X, y)

        info = {
            "version": make_version(data),
            "trained_at": datetime.now(UTC).isoformat(),
            "metrics": metrics,
        }
        # typical customer who stayed, predict.py uses it to explain scores
        typical_values = X[y == 0].median()
        save_model(model, typical_values, info)

        predictions = score_customers(session)
        save_predictions(session, predictions)

    info["scored_customers"] = count_risk_levels(predictions)
    return info


def load_training_data(session: Session) -> pd.DataFrame:
    # the newest snapshot has no outcome yet
    query = (
        select(CustomerFeatures.__table__)
        .where(CustomerFeatures.churned_next_60d.is_not(None))
        .order_by(CustomerFeatures.snapshot_date, CustomerFeatures.customer_id)
    )
    data = pd.read_sql(query, session.connection())
    if data.empty:
        raise NotReadyError("There is no training data. Run `make etl` first.")
    return data


def new_model() -> Pipeline:
    # the imputer is inside the pipeline, so it only learns from the training rows (data leakage)
    return make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(**MODEL_PARAMS, n_jobs=2))


def cross_validate(X: pd.DataFrame, y: pd.Series, customer_ids: pd.Series) -> dict:
    scores = pd.Series(0.0, index=X.index)
    auc_per_fold = []

    # grouped by customer, so nobody is in both training and test data (data leakage)
    folds = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=42)
    for train_rows, test_rows in folds.split(X, y, groups=customer_ids):
        model = new_model().fit(X.iloc[train_rows], y.iloc[train_rows])
        fold_scores = model.predict_proba(X.iloc[test_rows])[:, 1]
        scores.iloc[test_rows] = fold_scores
        auc_per_fold.append(round_metric(roc_auc_score(y.iloc[test_rows], fold_scores)))

    metrics = {
        "rows": len(X),
        "customers": int(customer_ids.nunique()),
        "churn_rate": round_metric(y.mean()),
        "roc_auc": round_metric(roc_auc_score(y, scores)),
        "roc_auc_per_fold": auc_per_fold,
        "average_precision": round_metric(average_precision_score(y, scores)),
    }
    for level, threshold in RISK_THRESHOLDS.items():
        metrics[f"at_{level}_threshold"] = threshold_metrics(y, scores, threshold)
    return metrics


def threshold_metrics(y: pd.Series, scores: pd.Series, threshold: float) -> dict:
    is_flagged = scores >= threshold
    return {
        "threshold": threshold,
        "flagged_rows": int(is_flagged.sum()),
        "precision": round_metric(precision_score(y, is_flagged, zero_division=0)),
        "recall": round_metric(recall_score(y, is_flagged)),
    }


def round_metric(value) -> float:
    return round(float(value), 4)  # numpy numbers cannot be saved as JSON


def make_version(data: pd.DataFrame) -> str:
    # same data and settings give the same version
    content = data.to_csv(index=False) + json.dumps(MODEL_PARAMS)
    fingerprint = hashlib.sha256(content.encode()).hexdigest()
    newest_snapshot = data["snapshot_date"].max().strftime("%Y%m%d")
    return f"rf-{newest_snapshot}-{fingerprint[:8]}"


def save_model(model: Pipeline, typical_values: pd.Series, info: dict) -> None:
    artifacts_dir = get_settings().artifacts_dir
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    version = info["version"]
    content = {"version": version, "model": model, "typical_values": typical_values}
    joblib.dump(content, artifacts_dir / f"{version}.joblib")
    # predict.py reads this to find the model file
    (artifacts_dir / "latest.json").write_text(json.dumps(info, indent=2))


def count_risk_levels(predictions: list[Prediction]) -> dict:
    counts = {"low": 0, "medium": 0, "high": 0}
    for prediction in predictions:
        counts[prediction.risk_level] += 1
    return counts


if __name__ == "__main__":
    print(json.dumps(train(), indent=2))
