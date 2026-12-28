"""Run the fixed evaluation questions and report quality, speed and cost.

Usage (from the backend folder):  python ../evals/run_evals.py [--min-pass-rate 1.0]

A question passes when the tools, the status AND the expected words are all correct.
The exit code is 1 when the pass rate is too low, so CI fails when the agent gets worse.
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

EVALS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVALS_DIR.parent / "backend"))

from sqlalchemy import delete  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from app.agent.loop import AgentResult, run_agent  # noqa: E402
from app.db import get_engine  # noqa: E402
from app.errors import AppError  # noqa: E402
from app.models import RetentionDraft  # noqa: E402


def check(case: dict, result: AgentResult) -> list[str]:
    """Return the problems found. An empty list means the question passed."""
    problems = []
    if sorted(result.state.tools_used) != sorted(case["expected_tools"]):
        problems.append(f"tools: expected {case['expected_tools']}, got {result.state.tools_used}")
    if result.answer.status != case["expected_status"]:
        problems.append(f"status: expected {case['expected_status']}, got {result.answer.status}")
    answer_text = result.answer.model_dump_json().lower()
    missing = [text for text in case["must_contain"] if text.lower() not in answer_text]
    if missing:
        problems.append(f"answer does not mention {missing}")
    return problems


def percentile_95(values: list[float]) -> float:
    return statistics.quantiles(values, n=20, method="inclusive")[-1]


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate the ChurnGuard agent.")
    parser.add_argument("--min-pass-rate", type=float, default=1.0)
    args = parser.parse_args()

    cases = json.loads((EVALS_DIR / "questions.json").read_text())
    rows, draft_ids, model = [], [], "unknown"
    for case in cases:
        try:
            result = run_agent(case["question"], case.get("customer_id"), source="eval")
        except AppError as exc:
            rows.append(
                {"id": case["id"], "problems": [f"error: {exc}"], "tools_ok": False, "latency_ms": None, "cost": 0}
            )
        else:
            problems = check(case, result)
            tools_ok = not any(problem.startswith("tools") for problem in problems)
            rows.append(
                {
                    "id": case["id"],
                    "problems": problems,
                    "tools_ok": tools_ok,
                    "latency_ms": result.latency_ms,
                    "cost": result.estimated_cost_usd,
                }
            )
            model = f"{result.mode} ({result.model})"
            if result.state.draft_id:
                draft_ids.append(result.state.draft_id)
        status = "FAIL" if rows[-1]["problems"] else "pass"
        print(f"{status}  #{case['id']:<3}{case['category']:<19}{case['question'][:70]}")
        for problem in rows[-1]["problems"]:
            print(f"        {problem}")

    # Do not leave test drafts in the Drafts view of the app.
    with Session(get_engine()) as session:
        session.execute(delete(RetentionDraft).where(RetentionDraft.id.in_(draft_ids)))
        session.commit()

    latencies = [row["latency_ms"] for row in rows if row["latency_ms"] is not None]
    summary = {
        "model": model,
        "questions": len(rows),
        "pass_rate": round(sum(not row["problems"] for row in rows) / len(rows), 4),
        "tool_selection_accuracy": round(sum(row["tools_ok"] for row in rows) / len(rows), 4),
        "latency_median_ms": round(statistics.median(latencies), 1) if latencies else None,
        "latency_p95_ms": round(percentile_95(latencies), 1) if len(latencies) > 1 else None,
        "estimated_cost_usd": round(sum(row["cost"] for row in rows), 6),
    }
    (EVALS_DIR / "results.json").write_text(json.dumps({"summary": summary, "results": rows}, indent=2))
    print("\n" + "\n".join(f"{name:<26}{value}" for name, value in summary.items()))
    return 0 if summary["pass_rate"] >= args.min_pass_rate else 1


if __name__ == "__main__":
    sys.exit(main())
