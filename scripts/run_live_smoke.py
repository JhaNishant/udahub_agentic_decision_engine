"""Run a bounded, redacted live verification against the configured OpenAI account."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agentic.config import PROJECT_ROOT
from agentic.database import bootstrap_all
from agentic.runtime import create_live_runtime
from agentic.schemas import TicketInput


REPORT_PATH = PROJECT_ROOT / "examples" / "live_smoke_report.json"


def redacted_record(name: str, outcome, state: dict) -> dict:
    return {
        "scenario": name,
        "route": outcome.route,
        "confidence": outcome.confidence,
        "cited_article_titles": outcome.cited_article_titles,
        "tool_names": [item["tool"] for item in outcome.tool_usage],
        "outcome": state["outcome"],
        "memory_count": len(state.get("memories", [])),
        "escalation_reason": outcome.escalation_reason,
    }


async def main() -> bool:
    records = []
    stage = "initialization"
    try:
        bootstrap_all(reset=True)
        runtime = await create_live_runtime()
        cases = [
            ("login_resolution", TicketInput(external_user_id="f556c0", text="I cannot log in and my password reset email never arrived.", channel="chat", urgency="normal", thread_id="live_login")),
            ("reservation_lookup", TicketInput(external_user_id="f556c0", text="Can you confirm my reservation and tell me where to find the QR code?", channel="email", urgency="normal", thread_id="live_reservation")),
            ("subscription_pause", TicketInput(external_user_id="88382b", text="Please pause my subscription until I am ready to use it again.", channel="crm", urgency="normal", thread_id="live_pause")),
            ("unsupported_request", TicketInput(external_user_id="f556c0", text="Please repair the elevator in my apartment building.", channel="social", urgency="high", thread_id="live_escalation")),
            ("memory_seed", TicketInput(external_user_id="f556c0", text="I cannot log in and my password reset email never arrived.", channel="chat", urgency="normal", thread_id="live_memory_one")),
            ("memory_recall", TicketInput(external_user_id="f556c0", text="I still cannot log in because the password reset email is missing.", channel="chat", urgency="normal", thread_id="live_memory_two")),
        ]
        stage = "ticket_processing"
        for name, ticket in cases:
            outcome, state = await runtime.run_ticket_with_state(ticket)
            records.append(redacted_record(name, outcome, state))

        by_name = {record["scenario"]: record for record in records}
        assert by_name["login_resolution"]["route"] == "resolution"
        assert "lookup_customer_context" in by_name["reservation_lookup"]["tool_names"]
        assert "manage_subscription" in by_name["subscription_pause"]["tool_names"]
        assert by_name["unsupported_request"]["route"] == "escalation"
        assert by_name["memory_recall"]["memory_count"] >= 1
    except Exception as error:
        if "invalid_api_key" in str(error):
            detail = "AuthenticationError: invalid_api_key"
        elif isinstance(error, ValueError):
            detail = f"ValueError: {error}"
        else:
            detail = type(error).__name__
        report = {"status": "failed", "stage": stage, "error": detail, "scenarios": records}
        REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        return False

    report = {"status": "passed", "scenarios": records}
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return True


if __name__ == "__main__":
    if not asyncio.run(main()):
        raise SystemExit(1)
