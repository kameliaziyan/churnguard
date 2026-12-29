import json
from dataclasses import dataclass
from datetime import UTC, date, datetime
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.errors import NotFoundError, NotReadyError
from app.ml.features import FEATURE_COLUMNS, describe_factor, to_model_input
from app.models import ChurnPrediction, CustomerFeatures

RISK_THRESHOLDS = {"high": 0.6, "medium": 0.35}  # a score below both is "low"
MAX_FACTORS = 4
MIN_IMPACT = 0.01  # smaller effects are not worth showing


@dataclass
class Prediction:
    customer_id: int
    snapshot_date: date
    model_version: str
    risk_score: float
    risk_level: str
    factors: list[dict]  # [{"feature", "description", "impact"}], strongest first


def risk_level(score: float) -> str:
    if score >= RISK_THRESHOLDS["high"]:
        return "high"
    if score >= RISK_THRESHOLDS["medium"]:
        return "medium"
    return "low"


def load_model() -> dict:
    # read latest.json every time, so a new model works without a restart
    artifacts_dir = get_settings().artifacts_dir
    latest_file = artifacts_dir / "latest.json"
    if not latest_file.exists():
        raise NotReadyError("No trained model found. Run `make train` first.")
    version = json.loads(latest_file.read_text())["version"]
    return load_model_file(artifacts_dir / f"{version}.joblib")


@lru_cache(maxsize=2)  # reading the file is slow
def load_model_file(path: Path) -> dict:
    return joblib.load(path)


def current_snapshot(session: Session) -> date:
    # "today" in the dataset
    snapshot = session.scalar(select(func.max(CustomerFeatures.snapshot_date)))
    if snapshot is None:
        raise NotReadyError("There is no customer data. Run `make data` and `make etl` first.")
    return snapshot


def load_current_features(session: Session, customer_id: int | None) -> pd.DataFrame:
    query = select(CustomerFeatures.__table__).where(CustomerFeatures.snapshot_date == current_snapshot(session))
    if customer_id is not None:
        query = query.where(CustomerFeatures.customer_id == customer_id)
    return pd.read_sql(query, session.connection())


def score_customers(session: Session, customer_id: int | None = None) -> list[Prediction]:
    saved_model = load_model()
    data = load_current_features(session, customer_id)
    if data.empty:
        raise NotFoundError(
            f"Customer {customer_id} does not exist or has already churned, so there is nothing to predict."
        )

    X = to_model_input(data)
    # the second column is the probability of churn
    scores = saved_model["model"].predict_proba(X)[:, 1]
    impacts = calculate_impacts(saved_model, X, scores)

    predictions = []
    for row in range(len(data)):
        score = float(scores[row])
        prediction = Prediction(
            customer_id=int(data["customer_id"].iloc[row]),
            snapshot_date=data["snapshot_date"].iloc[row],
            model_version=saved_model["version"],
            risk_score=round(score, 3),
            risk_level=risk_level(score),
            factors=top_factors(X.iloc[row], impacts.iloc[row]),
        )
        predictions.append(prediction)
    return predictions


def calculate_impacts(saved_model: dict, X: pd.DataFrame, scores) -> pd.DataFrame:
    # how much the score drops when one feature gets a typical value
    # features with the same information look less important than they are
    impacts = pd.DataFrame(index=X.index)
    for feature in FEATURE_COLUMNS:
        changed = X.copy()
        changed[feature] = saved_model["typical_values"][feature]
        new_scores = saved_model["model"].predict_proba(changed)[:, 1]
        impacts[feature] = scores - new_scores
    return impacts


def top_factors(values: pd.Series, impacts: pd.Series) -> list[dict]:
    # stable, so equal impacts always keep the same order
    strongest = impacts.sort_values(ascending=False, kind="stable").head(MAX_FACTORS)

    factors = []
    for feature, impact in strongest.items():
        if impact < MIN_IMPACT or pd.isna(values[feature]):
            continue
        description = describe_factor(feature, values[feature])
        factors.append({"feature": feature, "description": description, "impact": round(float(impact), 3)})
    return factors


def save_predictions(session: Session, predictions: list[Prediction]) -> None:
    for prediction in predictions:
        row = ChurnPrediction(
            customer_id=prediction.customer_id,
            snapshot_date=prediction.snapshot_date,
            model_version=prediction.model_version,
            risk_score=prediction.risk_score,
            risk_level=prediction.risk_level,
            factors=prediction.factors,
            predicted_at=datetime.now(UTC),
        )
        session.merge(row)
    session.commit()
