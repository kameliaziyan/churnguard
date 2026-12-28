"""Generate a reproducible, synthetic SaaS dataset as CSV files.

Usage:  python data/generator/generate.py [--customers 500] [--seed 42] [--out data/raw]

How churn is simulated
----------------------
Some customers go through a "trouble episode". While it lasts, a hidden `severity` between 0 and 1
rises and then fades. Severity does two things:
  1. it changes behaviour we can observe (fewer logins, more negative tickets, failed payments);
  2. some weeks later, it raises the weekly probability that the customer churns, even more so close
     to renewal. This delay is realistic (people complain first and leave later), and it is what
     makes an early warning possible at all.
The model never sees severity. It has to infer it from behaviour, as it would in real life. Because
churn is drawn at random, some troubled customers stay and some healthy ones leave.
"""

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

# "Today" in the dataset. It is fixed so that everybody gets exactly the same data.
AS_OF = date(2026, 12, 15)
HISTORY_DAYS = 365
CHURN_DELAY_DAYS = 42  # time between the first symptoms and the higher churn probability

INDUSTRIES = ["Retail", "Healthcare", "Finance", "Education", "Logistics", "Manufacturing"]
COUNTRIES = ["Finland", "Germany", "France", "Spain", "Sweden", "Netherlands", "United Kingdom"]
FIRST_NAMES = [
    "Anna",
    "Ben",
    "Chloe",
    "David",
    "Elena",
    "Farid",
    "Grace",
    "Hugo",
    "Iris",
    "Jonas",
    "Lina",
    "Omar",
]
LAST_NAMES = [
    "Berg",
    "Costa",
    "Dubois",
    "Eklund",
    "Fischer",
    "Garcia",
    "Hansen",
    "Korhonen",
    "Moreau",
    "Novak",
]
NAME_STARTS = [
    "Nor",
    "Bri",
    "Cal",
    "Del",
    "Ever",
    "Fin",
    "Gal",
    "Hal",
    "Jun",
    "Kel",
    "Lum",
    "Mer",
    "Nex",
    "Oro",
    "Pel",
    "Quil",
    "Ros",
    "Sol",
    "Tal",
    "Umb",
    "Vel",
    "Wex",
    "Xan",
    "Yor",
    "Zen",
]
NAME_ENDS = [
    "vexa",
    "lane",
    "tria",
    "dora",
    "mont",
    "wick",
    "phos",
    "bria",
    "cor",
    "dell",
    "field",
    "gate",
    "haven",
    "ora",
    "keld",
    "lyn",
    "mara",
    "nova",
    "quist",
    "rion",
    "stad",
    "thera",
    "vale",
    "zio",
]
NAME_SUFFIXES = ["Labs", "Systems", "Group", "Solutions", "Partners", "Works"]

PLANS = {  # plan: (minimum seats, maximum seats, price per seat)
    "starter": (3, 5, 25),
    "growth": (5, 10, 40),
    "enterprise": (9, 16, 60),
}
FEATURES = ["report_created", "dashboard_viewed", "integration_synced", "export_run", "automation_run"]
SUBJECTS = {
    "negative": [
        "App is too slow to use",
        "Integration keeps failing",
        "Still waiting for a fix",
        "Data missing from our report",
        "Considering other vendors",
    ],
    "neutral": [
        "How do I add a user?",
        "Question about our invoice",
        "Need help with an export",
        "API rate limit question",
    ],
    "positive": ["Thanks for the new dashboard", "Feature idea for reports"],
}


def make_customers(rng: np.random.Generator, count: int) -> pd.DataFrame:
    """Static customer facts, subscription terms, and the hidden trouble episode."""
    all_names = [start + end for start in NAME_STARTS for end in NAME_ENDS]
    if count > len(all_names):
        raise ValueError(f"At most {len(all_names)} customers are supported.")
    names = rng.permutation(all_names)[:count]

    rows = []
    for index in range(count):
        plan = rng.choice(list(PLANS), p=[0.45, 0.38, 0.17])
        min_seats, max_seats, seat_price = PLANS[plan]
        seats = int(rng.integers(min_seats, max_seats + 1))
        contact = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
        has_trouble = rng.random() < 0.50
        rows.append(
            {
                "customer_id": index + 1,
                "name": f"{names[index]} {rng.choice(NAME_SUFFIXES)}",
                "industry": rng.choice(INDUSTRIES),
                "country": rng.choice(COUNTRIES),
                "contact_name": contact,
                "contact_email": f"{contact.lower().replace(' ', '.')}@{names[index].lower()}.example",
                "signup_days_ago": int(rng.integers(100, 900)),
                "plan": plan,
                "seats": seats,
                "mrr": seats * seat_price,
                "term_months": int(rng.choice([3, 12], p=[0.35, 0.65])),
                "login_rate": rng.uniform(0.10, 0.35),  # chance that a user logs in on a weekday
                "trouble_start_days_ago": int(rng.integers(10, 340)) if has_trouble else -1,
                "trouble_length_days": int(rng.integers(120, 240)),
                "trouble_peak": rng.uniform(0.4, 1.0),
                # Troubled customers do not all show the same symptoms.
                "shows_usage_drop": rng.random() < 0.85,
                "shows_bad_tickets": rng.random() < 0.65,
                "shows_failed_payments": rng.random() < 0.50,
                "can_churn": True,
            }
        )
    customers = pd.DataFrame(rows)

    # Customer 1 is a hand-made demo account: a clear, recent, still active problem case.
    demo = {
        "name": "Acme Corp",
        "contact_name": "Elena Fischer",
        "contact_email": "elena.fischer@acme.example",
        "industry": "Logistics",
        "country": "Germany",
        "plan": "enterprise",
        "seats": 14,
        "mrr": 840,
        "signup_days_ago": 700,
        "term_months": 12,
        "login_rate": 0.32,
        "trouble_start_days_ago": 60,
        "trouble_length_days": 150,
        "trouble_peak": 0.95,
        "shows_usage_drop": True,
        "shows_bad_tickets": True,
        "shows_failed_payments": True,
        "can_churn": False,
    }
    for column, value in demo.items():
        customers.loc[0, column] = value
    return customers


def severity_by_day(customer) -> np.ndarray:
    """Hidden trouble level for each day of the history (index 0 = oldest day)."""
    severity = np.zeros(HISTORY_DAYS)
    if customer.trouble_start_days_ago < 0:
        return severity
    start = HISTORY_DAYS - customer.trouble_start_days_ago
    days = np.arange(HISTORY_DAYS) - start
    ramp_up = np.clip(days / 30, 0, 1)
    fade_out = np.clip((customer.trouble_length_days - days) / 30, 0, 1)
    return customer.trouble_peak * ramp_up * fade_out


def days_to_renewal_by_day(customer) -> np.ndarray:
    """Approximate countdown to the next renewal, using 30.4-day months."""
    term_days = customer.term_months * 30.4
    days_since_signup = np.arange(HISTORY_DAYS) + customer.signup_days_ago - HISTORY_DAYS
    return term_days - (days_since_signup % term_days)


def simulate_churn_day(rng, customer, severity: np.ndarray, first_day: int) -> int | None:
    """Draw once per week whether the customer leaves. Returns a day index or None."""
    if not customer.can_churn:
        return None
    renewal = days_to_renewal_by_day(customer)
    for day in range(first_day + 60, HISTORY_DAYS, 7):
        earlier_severity = severity[max(day - CHURN_DELAY_DAYS, 0)]
        weekly_probability = 0.0008 + 0.11 * earlier_severity**2
        if renewal[day] < 30:
            weekly_probability *= 2.5
        if rng.random() < weekly_probability:
            return day
    return None


def simulate_usage(rng, customer, severity, days: np.ndarray, dates: np.ndarray) -> pd.DataFrame:
    """One 'login' row per user and active day, plus rows for the features used that day."""
    weekday = dates[days].astype("datetime64[D]").astype(int)
    is_weekend = ((weekday + 3) % 7) >= 5  # 1970-01-01 was a Thursday
    drop = 0.85 * severity[days] if customer.shows_usage_drop else 0
    login_chance = customer.login_rate * (1 - drop) * np.where(is_weekend, 0.15, 1.0)

    user_enthusiasm = rng.gamma(0.8, 1.25, size=customer.seats)  # a few heavy users, many occasional ones
    logged_in = rng.random((len(days), customer.seats)) < np.outer(login_chance, user_enthusiasm)
    day_index, user_index = np.nonzero(logged_in)
    logins = pd.DataFrame(
        {
            "user_id": user_index + 1,
            "event_type": "login",
            "event_date": dates[days][day_index],
            "quantity": rng.integers(1, 4, size=len(day_index)),
        }
    )

    used_feature = rng.random(len(logins)) < 0.55
    features = logins[used_feature].copy()
    # A customer usually relies on some features much more than on others.
    preference = rng.dirichlet(np.full(len(FEATURES), 0.8))
    features["event_type"] = rng.choice(FEATURES, size=len(features), p=preference)
    features["quantity"] = rng.integers(1, 9, size=len(features))
    return pd.concat([logins, features], ignore_index=True)


def simulate_tickets(rng, customer, severity, days, dates) -> pd.DataFrame:
    trouble = severity[days] if customer.shows_bad_tickets else np.zeros(len(days))
    opened = np.nonzero(rng.random(len(days)) < 0.010 + 0.07 * trouble)[0]
    rows = []
    for position in opened:
        level = trouble[position]
        negative = 0.15 + 0.70 * level
        sentiment = rng.choice(
            ["negative", "neutral", "positive"], p=[negative, (1 - negative) * 0.75, (1 - negative) * 0.25]
        )
        created = pd.Timestamp(dates[days[position]]) + pd.Timedelta(minutes=int(rng.integers(8 * 60, 18 * 60)))
        hours_to_resolve = rng.gamma(2.0, 12 + 50 * level)
        resolved = created + pd.Timedelta(hours=float(hours_to_resolve))
        rows.append(
            {
                "subject": rng.choice(SUBJECTS[sentiment]),
                "sentiment": sentiment,
                "created_at": created,
                # Tickets not resolved by "today" are still open.
                "resolved_at": resolved.floor("s") if resolved < pd.Timestamp(AS_OF) else pd.NaT,
            }
        )
    return pd.DataFrame(rows, columns=["subject", "sentiment", "created_at", "resolved_at"])


def simulate_payments(rng, customer, severity, days, dates) -> pd.DataFrame:
    """One payment attempt every 30 days, with a retry a week later when it fails."""
    rows = []
    for day in days[int(rng.integers(0, 30)) :: 30]:
        failure_chance = 0.03 + (0.65 * severity[day] if customer.shows_failed_payments else 0)
        failed = rng.random() < failure_chance
        rows.append((dates[day], "failed" if failed else "paid"))
        if failed and day + 7 <= days[-1]:
            retry_failed = rng.random() < failure_chance
            rows.append((dates[day + 7], "failed" if retry_failed else "paid"))
    payments = pd.DataFrame(rows, columns=["payment_date", "status"])
    payments["amount"] = float(customer.mrr)
    return payments


def add_dirt(rng, tables: dict[str, pd.DataFrame]) -> None:
    """Damage a small share of the rows on purpose, so the ETL has something real to clean."""

    def sample(table: str, share: float):
        return tables[table].sample(frac=share, random_state=int(rng.integers(1_000_000_000))).index

    # Skip the first row (Acme) so that the demo account always stays complete.
    tables["customers"].loc[sample("customers", 0.02).difference([0]), "industry"] = None
    messy = sample("customers", 0.03).difference([0])
    tables["customers"].loc[messy, "country"] = " " + tables["customers"].loc[messy, "country"].str.lower()
    tables["subscriptions"].loc[sample("subscriptions", 0.02).difference([0]), "mrr"] = None
    tables["usage_events"].loc[sample("usage_events", 0.001), "quantity"] = -1
    tables["usage_events"].loc[sample("usage_events", 0.0005), "customer_id"] = 999_999
    tables["support_tickets"].loc[sample("support_tickets", 0.02), "sentiment"] = None
    bad_dates = sample("support_tickets", 0.01)
    tables["support_tickets"].loc[bad_dates, "resolved_at"] = tables["support_tickets"].loc[
        bad_dates, "created_at"
    ] - pd.Timedelta(days=2)
    tables["payments"].loc[sample("payments", 0.005), "status"] = "unknown"

    for name, share in {
        "customers": 0.01,
        "usage_events": 0.005,
        "support_tickets": 0.01,
        "payments": 0.01,
    }.items():
        duplicates = tables[name].loc[sample(name, share)]
        tables[name] = pd.concat([tables[name], duplicates], ignore_index=True)


def generate(count: int = 500, seed: int = 42) -> dict[str, pd.DataFrame]:
    """Build all raw tables in memory. The same count and seed always give the same data."""
    rng = np.random.default_rng(seed)
    people = make_customers(rng, count)
    # The history covers the 365 days BEFORE "today", so today itself has no data yet.
    dates = np.datetime64(AS_OF) - np.arange(HISTORY_DAYS, 0, -1).astype("timedelta64[D]")

    usage, tickets, payments, churn_dates = [], [], [], []
    for customer in people.itertuples():
        severity = severity_by_day(customer)
        first_day = max(0, HISTORY_DAYS - customer.signup_days_ago)
        churn_day = simulate_churn_day(rng, customer, severity, first_day)
        churn_dates.append(None if churn_day is None else dates[churn_day])
        days = np.arange(first_day, HISTORY_DAYS if churn_day is None else churn_day)

        for simulate, collected in [
            (simulate_usage, usage),
            (simulate_tickets, tickets),
            (simulate_payments, payments),
        ]:
            table = simulate(rng, customer, severity, days, dates)
            table.insert(0, "customer_id", customer.customer_id)
            collected.append(table)

    people["signup_date"] = [np.datetime64(AS_OF) - np.timedelta64(d, "D") for d in people["signup_days_ago"]]
    people["churn_date"] = pd.to_datetime(pd.Series(churn_dates, dtype="object"))
    people["churned"] = people["churn_date"].notna()

    customers = people[
        [
            "customer_id",
            "name",
            "industry",
            "country",
            "contact_name",
            "contact_email",
            "signup_date",
            "churned",
            "churn_date",
        ]
    ].copy()
    subscriptions = people[["customer_id", "plan", "seats", "mrr", "term_months"]].copy()
    subscriptions["start_date"] = people["signup_date"]
    subscriptions.insert(0, "subscription_id", subscriptions["customer_id"])

    tables = {"customers": customers, "subscriptions": subscriptions}
    for name, parts, id_column in [
        ("usage_events", usage, "event_id"),
        ("support_tickets", tickets, "ticket_id"),
        ("payments", payments, "payment_id"),
    ]:
        table = pd.concat([part for part in parts if len(part)], ignore_index=True)
        table.insert(0, id_column, np.arange(1, len(table) + 1))
        tables[name] = table

    add_dirt(rng, tables)
    return tables


def write_csv(tables: dict[str, pd.DataFrame], out_dir: Path, seed: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out_dir / f"{name}.csv", index=False)
    metadata = {
        "as_of": AS_OF.isoformat(),
        "seed": seed,
        "rows": {name: len(t) for name, t in tables.items()},
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the synthetic ChurnGuard dataset.")
    parser.add_argument("--customers", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "raw")
    args = parser.parse_args()

    tables = generate(args.customers, args.seed)
    write_csv(tables, args.out, args.seed)
    print(f"Wrote {args.out} (seed={args.seed}, as of {AS_OF})")
    for name, table in tables.items():
        print(f"  {name:<16}{len(table):>8} rows")
    churned = tables["customers"].drop_duplicates()["churned"].mean()
    print(f"  churned customers: {churned:.1%}")


if __name__ == "__main__":
    main()
