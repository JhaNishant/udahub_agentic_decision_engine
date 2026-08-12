"""Typed contracts shared by agents, tools, the graph, and the CLI."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field, field_validator


Channel = Literal["chat", "email", "social", "crm"]
Urgency = Literal["low", "normal", "high", "urgent"]
IssueCategory = Literal["access", "billing", "subscription", "reservation", "account", "technical", "other"]
Route = Literal["operations", "resolution", "escalation"]


class TicketInput(BaseModel):
    external_user_id: str = Field(min_length=1)
    text: str = Field(min_length=3)
    channel: Channel = "chat"
    urgency: Urgency = "normal"
    received_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    history: list[str] = Field(default_factory=list)
    thread_id: str = Field(min_length=1)

    @field_validator("text")
    @classmethod
    def strip_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("ticket text cannot be blank")
        return value


class Classification(BaseModel):
    category: IssueCategory
    urgency: Urgency
    sentiment: Literal["positive", "neutral", "negative", "frustrated"]
    complexity: Literal["low", "medium", "high"]
    required_tools: list[Literal["lookup_customer_context", "manage_subscription"]] = Field(default_factory=list)
    requested_action: Literal["pause", "cancel", "none"] = "none"
    rationale: str = Field(min_length=3)


class ResponseDraft(BaseModel):
    answer: str = Field(min_length=8)
    cited_article_titles: list[str] = Field(min_length=1)
    preference_facts: list[str] = Field(default_factory=list)


class EscalationDraft(BaseModel):
    summary: str = Field(min_length=8)
    reason: str = Field(min_length=3)
    priority: Urgency


class TicketOutcome(BaseModel):
    ticket_id: str
    route: Route
    response: str
    confidence: float = Field(ge=0, le=1)
    cited_article_titles: list[str]
    tool_usage: list[dict]
    escalation_reason: str | None = None
