"""OpenAI compatible decision contracts for the specialized UDA Hub agents."""

from __future__ import annotations

import json
from typing import Any, Protocol

from langchain_core.messages import HumanMessage, SystemMessage

from agentic.schemas import Classification, EscalationDraft, ResponseDraft


class DecisionModel(Protocol):
    async def classify(self, ticket: dict[str, Any], memories: list[dict[str, Any]]) -> Classification: ...
    async def compose(self, ticket: dict[str, Any], classification: dict[str, Any], articles: list[dict[str, Any]], memories: list[dict[str, Any]], tool_results: list[dict[str, Any]]) -> ResponseDraft: ...
    async def escalate(self, ticket: dict[str, Any], classification: dict[str, Any], reason: str, articles: list[dict[str, Any]], tool_results: list[dict[str, Any]]) -> EscalationDraft: ...


class OpenAIDecisionModel:
    """Live model adapter. It is intentionally the only production decision engine."""

    def __init__(self, model_name: str, reasoning_effort: str, timeout_seconds: float, base_url: str | None = None) -> None:
        from langchain_openai import ChatOpenAI

        self._model = ChatOpenAI(
            model=model_name,
            temperature=0,
            reasoning_effort=reasoning_effort,
            use_responses_api=True,
            timeout=timeout_seconds,
            base_url=base_url or None,
        )

    async def classify(self, ticket: dict[str, Any], memories: list[dict[str, Any]]) -> Classification:
        prompt = """You are the Classifier Agent for CultPass support. Classify only the supplied ticket.
Use ticket text and metadata, including channel, urgency, received time, and prior memory.
Select lookup_customer_context when account, access status, or reservation facts are needed. Select manage_subscription only for an explicit pause or cancellation request.
Never select an action for a refund; that needs escalation. Return the required structured object."""
        model = self._model.with_structured_output(Classification)
        return await model.ainvoke([
            SystemMessage(content=prompt),
            HumanMessage(content=json.dumps({"ticket": ticket, "long_term_memory": memories}, default=str)),
        ])

    async def compose(self, ticket: dict[str, Any], classification: dict[str, Any], articles: list[dict[str, Any]], memories: list[dict[str, Any]], tool_results: list[dict[str, Any]]) -> ResponseDraft:
        prompt = """You are the Resolution Agent for CultPass support.
Write a direct, helpful customer response. Every instructional or policy claim must be grounded in the supplied knowledge articles. Do not invent policy, fees, availability, or refunds.
Customer data from tool results may only personalize the answer or confirm a completed action. Cite one or more supplied article titles exactly. Return the required structured object."""
        model = self._model.with_structured_output(ResponseDraft)
        return await model.ainvoke([
            SystemMessage(content=prompt),
            HumanMessage(content=json.dumps({
                "ticket": ticket, "classification": classification, "articles": articles,
                "long_term_memory": memories, "tool_results": tool_results,
            }, default=str)),
        ])

    async def escalate(self, ticket: dict[str, Any], classification: dict[str, Any], reason: str, articles: list[dict[str, Any]], tool_results: list[dict[str, Any]]) -> EscalationDraft:
        prompt = """You are the Escalation Agent for CultPass support.
Create a concise handoff summary for a human specialist. Include the customer issue, customer stated urgency, classification, article evidence, attempted tools, and exact escalation reason. Do not promise a resolution. Return the required structured object."""
        model = self._model.with_structured_output(EscalationDraft)
        return await model.ainvoke([
            SystemMessage(content=prompt),
            HumanMessage(content=json.dumps({
                "ticket": ticket, "classification": classification, "reason": reason,
                "articles": articles, "tool_results": tool_results,
            }, default=str)),
        ])
