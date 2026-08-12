"""Reusable live runtime for UDA Hub command and smoke test sessions."""

from __future__ import annotations

import json
import os
from typing import Any

from agentic.agents.decision import OpenAIDecisionModel
from agentic.config import DEFAULT_EMBEDDING_MODEL, DEFAULT_MODEL, DEFAULT_REASONING_EFFORT, LIVE_TIMEOUT_SECONDS, LOG_PATH, OPENAI_BASE_URL, validate_live_configuration
from agentic.database import prepare_knowledge_embeddings
from agentic.embeddings import OpenAIEmbeddingProvider
from agentic.observability import EventLogger
from agentic.schemas import TicketInput, TicketOutcome
from agentic.tools.gateway import MCPToolGateway
from agentic.workflow import build_workflow, initial_state


class LiveRuntime:
    """One compiled graph instance that preserves thread state for its lifetime."""

    def __init__(self, graph) -> None:
        self.graph = graph

    @staticmethod
    def outcome_from_state(state: dict[str, Any]) -> TicketOutcome:
        return TicketOutcome(
            ticket_id=state["ticket_record"]["ticket_id"], route=state["route"], response=state["response"],
            confidence=state["confidence"], cited_article_titles=state.get("cited_article_titles", []),
            tool_usage=state.get("tool_usage", []), escalation_reason=state.get("escalation_reason"),
        )

    async def run_ticket_with_state(self, ticket: TicketInput) -> tuple[TicketOutcome, dict[str, Any]]:
        config = {"configurable": {"thread_id": ticket.thread_id}}
        previous_state = self.graph.get_state(config)
        session_history = []
        if previous_state and previous_state.values:
            for message in previous_state.values.get("messages", [])[-8:]:
                if message.name in {"customer", "customer_history", "resolution_agent", "escalation_agent"}:
                    session_history.append(str(message.content))
        ticket_with_context = ticket.model_copy(update={"history": [*ticket.history, *session_history]})
        state = await self.graph.ainvoke(initial_state(ticket_with_context.model_dump(mode="json")), config=config)
        return self.outcome_from_state(state), state

    def inspect_thread(self, thread_id: str) -> dict[str, Any]:
        """Return an inspectable, secret-free session summary for the active runtime."""
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = self.graph.get_state(config)
        values = snapshot.values if snapshot else {}
        history = list(self.graph.get_state_history(config))
        return {
            "thread_id": thread_id,
            "state_steps": len(history),
            "message_names": [message.name for message in values.get("messages", [])],
            "route": values.get("route"),
            "tool_usage": [item["tool"] for item in values.get("tool_usage", [])],
        }

    async def run_ticket(self, ticket: TicketInput, inspect_state: bool = False) -> TicketOutcome:
        outcome, state = await self.run_ticket_with_state(ticket)
        if inspect_state:
            print(json.dumps(self.inspect_thread(ticket.thread_id), indent=2))
        return outcome


async def create_live_runtime() -> LiveRuntime:
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is required for live UDA Hub decisions.")
    validate_live_configuration()
    embedding_provider = OpenAIEmbeddingProvider(DEFAULT_EMBEDDING_MODEL, OPENAI_BASE_URL)
    await prepare_knowledge_embeddings(embedding_provider)
    tools = MCPToolGateway()
    await tools.start()
    graph = build_workflow(
        OpenAIDecisionModel(DEFAULT_MODEL, DEFAULT_REASONING_EFFORT, LIVE_TIMEOUT_SECONDS, OPENAI_BASE_URL),
        embedding_provider,
        tools,
        EventLogger(LOG_PATH),
    )
    return LiveRuntime(graph)
