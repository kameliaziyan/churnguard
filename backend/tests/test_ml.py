import pytest

from app.errors import NotFoundError
from app.ml.predict import MAX_FACTORS, risk_level, score_customers
from app.ml.train import train


def test_training_reports_metrics_and_beats_random_guessing(training_info):
    metrics = training_info["metrics"]
    assert 0.6 < metrics["roc_auc"] <= 1
    assert metrics["at_high_threshold"].keys() == {"threshold", "flagged_rows", "precision", "recall"}
    # Finding churners among flagged customers must be easier than picking customers at random.
    assert metrics["at_medium_threshold"]["precision"] > metrics["churn_rate"]


def test_same_data_gives_the_same_model_version(training_info):
    assert training_info["version"].startswith("rf-")
    assert train()["version"] == training_info["version"]


def test_prediction_shape(session):
    [prediction] = score_customers(session, 1)
    assert 0 <= prediction.risk_score <= 1
    assert prediction.risk_level == risk_level(prediction.risk_score)
    assert prediction.model_version.startswith("rf-")
    assert 0 < len(prediction.factors) <= MAX_FACTORS
    impacts = [factor["impact"] for factor in prediction.factors]
    assert impacts == sorted(impacts, reverse=True)
    assert all(factor["description"] for factor in prediction.factors)


def test_scoring_one_customer_matches_scoring_everyone(session):
    [alone] = score_customers(session, 1)
    together = next(p for p in score_customers(session) if p.customer_id == 1)
    assert alone == together


@pytest.mark.parametrize(
    ("score", "level"),
    [(0.0, "low"), (0.349, "low"), (0.35, "medium"), (0.599, "medium"), (0.6, "high"), (1.0, "high")],
)
def test_risk_level_boundaries(score, level):
    assert risk_level(score) == level


def test_churned_or_unknown_customers_cannot_be_scored(session, churned_customer_id):
    for customer_id in (churned_customer_id, 999_999):
        with pytest.raises(NotFoundError):
            score_customers(session, customer_id)
