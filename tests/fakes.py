from __future__ import annotations

from typing import Any

from agentic.schemas import Classification, EscalationDraft, ResponseDraft


class FakeDecisionModel:
    """Canned decisions keep graph tests free from API cost and network variance."""

    async def classify(self, ticket: dict[str, Any], memories: list[dict[str, Any]]) -> Classification:
        text = ticket["text"].lower()
        if "pause" in text:
            return Classification(category="subscription", urgency="normal", sentiment="neutral", complexity="low", required_tools=["lookup_customer_context", "manage_subscription"], requested_action="pause", rationale="The customer explicitly requested a pause.")
        if "cancel" in text:
            return Classification(category="subscription", urgency="normal", sentiment="neutral", complexity="low", required_tools=["lookup_customer_context", "manage_subscription"], requested_action="cancel", rationale="The customer explicitly requested cancellation.")
        if "reservation" in text or "qr" in text:
            return Classification(category="reservation", urgency="normal", sentiment="neutral", complexity="medium", required_tools=["lookup_customer_context"], rationale="Reservation facts require customer context.")
        if "blocked" in text:
            return Classification(category="account", urgency=ticket["urgency"], sentiment="frustrated", complexity="medium", required_tools=["lookup_customer_context"], rationale="Account status requires customer context.")
        if "outage" in text:
            return Classification(category="technical", urgency="urgent", sentiment="frustrated", complexity="high", rationale="An outage is urgent and complex.")
        if "login" in text or "password" in text:
            return Classification(category="access", urgency=ticket["urgency"], sentiment="frustrated" if "cannot" in text else "neutral", complexity="low", rationale="This is an access issue.")
        return Classification(category="other", urgency=ticket["urgency"], sentiment="neutral", complexity="medium", rationale="No supported CultPass category matches.")

    async def compose(self, ticket: dict[str, Any], classification: dict[str, Any], articles: list[dict[str, Any]], memories: list[dict[str, Any]], tool_results: list[dict[str, Any]]) -> ResponseDraft:
        title = articles[0]["title"]
        extra = " Your previous support context was considered." if memories else ""
        session_extra = " Your current session context was considered." if ticket.get("history") else ""
        return ResponseDraft(answer=f"Based on {title}, here is the next supported step for your CultPass request.{extra}{session_extra}", cited_article_titles=[title], preference_facts=["prefers self service guidance"])

    async def escalate(self, ticket: dict[str, Any], classification: dict[str, Any], reason: str, articles: list[dict[str, Any]], tool_results: list[dict[str, Any]]) -> EscalationDraft:
        return EscalationDraft(summary=f"Human handoff needed: {reason}", reason=reason, priority=classification["urgency"])


class UnsupportedCitationDecisionModel(FakeDecisionModel):
    """Deliberately invalid draft used to prove the grounding boundary."""

    async def compose(self, ticket: dict[str, Any], classification: dict[str, Any], articles: list[dict[str, Any]], memories: list[dict[str, Any]], tool_results: list[dict[str, Any]]) -> ResponseDraft:
        return ResponseDraft(
            answer="This draft must never be returned because its source was not retrieved.",
            cited_article_titles=["Invented Support Article"],
        )
