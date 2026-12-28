import generate
import pandas as pd


def test_same_seed_gives_identical_data(raw_tables):
    again = generate.generate(count=150, seed=7)
    for name, table in raw_tables.items():
        pd.testing.assert_frame_equal(table, again[name])


def test_different_seed_gives_different_data(raw_tables):
    other = generate.generate(count=150, seed=8)
    assert not raw_tables["customers"]["name"].equals(other["customers"]["name"])


def test_dataset_has_all_tables_and_a_realistic_churn_rate(raw_tables):
    assert set(raw_tables) == {"customers", "subscriptions", "usage_events", "support_tickets", "payments"}
    customers = raw_tables["customers"].drop_duplicates("customer_id")
    assert len(customers) == 150
    assert customers["name"].is_unique
    assert 0.08 < customers["churned"].mean() < 0.40


def test_churned_customers_have_no_activity_after_leaving(raw_tables):
    customers = raw_tables["customers"].drop_duplicates("customer_id")
    events = raw_tables["usage_events"].merge(customers[customers["churned"]], on="customer_id")
    assert len(events) > 0
    assert (events["event_date"] < events["churn_date"]).all()


def test_churners_show_warning_signs_before_leaving(raw_tables):
    """The signal the model should learn: churners have more failed payments and negative tickets."""
    customers = raw_tables["customers"].drop_duplicates("customer_id").set_index("customer_id")
    for table, column, bad_value in [("payments", "status", "failed"), ("support_tickets", "sentiment", "negative")]:
        rows = raw_tables[table]
        is_bad = rows[column] == bad_value
        churned = rows["customer_id"].map(customers["churned"])
        assert is_bad[churned].mean() > is_bad[~churned].mean()
