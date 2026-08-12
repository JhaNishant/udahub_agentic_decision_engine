"""Offline A B evaluator for the standard and conservative routing thresholds."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agentic.config import KNOWLEDGE_CONFIDENCE_THRESHOLD, PROJECT_ROOT


def route_for(score: float, requires_tools: bool, strategy: str) -> str:
    threshold = KNOWLEDGE_CONFIDENCE_THRESHOLD if strategy == "standard" else 0.75
    if score < threshold:
        return "escalation"
    return "operations" if requires_tools else "resolution"


def main() -> None:
    fixtures = json.loads((PROJECT_ROOT / "tests" / "fixtures" / "tickets.json").read_text())
    synthetic_scores = {"login": 0.91, "pause": 0.88, "unknown": 0.14}
    results = []
    for strategy in ("standard", "conservative"):
        correct = 0
        for ticket in fixtures:
            route = route_for(synthetic_scores[ticket["name"]], ticket["name"] == "pause", strategy)
            correct += route == ticket["expected_route"]
        results.append({"strategy": strategy, "routing_accuracy": correct / len(fixtures), "escalation_rate": sum(route_for(synthetic_scores[item["name"]], item["name"] == "pause", strategy) == "escalation" for item in fixtures) / len(fixtures), "estimated_token_cost_usd": 0.0})
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
