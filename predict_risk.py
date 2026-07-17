"""Train a simple model and score fictional tickets for SLA breach risk."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def load_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def features(row: dict) -> dict:
    return {
        "category": row["category"],
        "priority": row["priority"],
        "age_hours": float(row["age_hours"]),
        "reassignment_count": int(row["reassignment_count"]),
        "open_weekend": int(row["open_weekend"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_file", type=Path)
    args = parser.parse_args()
    rows = load_rows(args.training_file)
    x = [features(row) for row in rows]
    y = [int(row["sla_breached"]) for row in rows]

    model = Pipeline(
        [
            ("vectorize", DictVectorizer()),
            ("classifier", LogisticRegression(max_iter=1_000, random_state=42)),
        ]
    ).fit(x, y)

    open_tickets = [
        {"ticket_id": "INC-NEW-1", "category": "VDI", "priority": "P2", "age_hours": 9, "reassignment_count": 2, "open_weekend": 0},
        {"ticket_id": "INC-NEW-2", "category": "Login", "priority": "P3", "age_hours": 2, "reassignment_count": 0, "open_weekend": 0},
        {"ticket_id": "INC-NEW-3", "category": "Network", "priority": "P1", "age_hours": 5, "reassignment_count": 3, "open_weekend": 1},
    ]
    scores = model.predict_proba([features(row) for row in open_tickets])[:, 1]
    for ticket, score in zip(open_tickets, scores):
        level = "HIGH" if score >= 0.65 else "MEDIUM" if score >= 0.35 else "LOW"
        print(f"{ticket['ticket_id']}: {level} risk ({score:.1%})")


if __name__ == "__main__":
    main()
