"""Custom Supervisor LangGraph for UDA Hub. No prebuilt workflow is used."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from agentic.agents.decision import DecisionModel
from agentic.config import KNOWLEDGE_CONFIDENCE_THRESHOLD
from agentic.tools.services import append_agent_message, find_long_term_memories, record_ticket, store_interaction
from agentic.embeddings import EmbeddingProvider
from agentic.observability import EventLogger
from agentic.tools.gateway import SupportToolGateway


class SupportState(TypedDict, total=False):
    ticket: dict[str, Any]
    ticket_record: dict[str, Any]
    messages: Annotated[list[BaseMessage], add_messages]
    query_embedding: list[float]
    memories: list[dict[str, Any]]
    classification: dict[str, Any]
    articles: list[dict[str, Any]]
    confidence: float
    route: str
    next_node: str
    routing_reason: str
    tool_usage: list[dict[str, Any]]
    response: str
    cited_article_titles: list[str]
    preference_facts: list[str]
    escalation_reason: str
    outcome: str


def _age_hours(received_at: str) -> float:
    try:
        parsed = datetime.fromisoformat(received_at.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return max(0.0, (datetime.now(timezone.utc) - parsed).total_seconds() / 3600)
    except ValueError:
        return 0.0


def build_workflow(
    decision_model: DecisionModel,
    embedding_provider: EmbeddingProvider,
    tools: SupportToolGateway,
    logger: EventLogger,
):
    """Build a compiled StateGraph around the explicitly documented Supervisor pattern."""

    async def intake_and_context_agent(state: SupportState) -> dict[str, Any]:
        ticket = state["ticket"]
        record = record_ticket(ticket)
        embedding = await embedding_provider.embed(ticket["text"])
        memories = find_long_term_memories(record["core_user_id"], embedding)
        logger.emit("ticket_intake", ticket["thread_id"], ticket_id=record["ticket_id"], channel=ticket["channel"], customer_exists=record["customer_exists"])
        logger.emit("long_term_memory_retrieval", ticket["thread_id"], memory_count=len(memories))
        return {
            "ticket_record": record,
            "query_embedding": embedding,
            "memories": memories,
            "messages": [AIMessage(name="intake_context_agent", content=f"Ticket {record['ticket_id']} recorded; loaded {len(memories)} prior memories.")],
        }

    async def classifier_agent(state: SupportState) -> dict[str, Any]:
        classification = await decision_model.classify(state["ticket"], state.get("memories", []))
        result = classification.model_dump()
        logger.emit("classification", state["ticket"]["thread_id"], **result)
        return {"classification": result, "messages": [AIMessage(name="classifier_agent", content=str(result))]}

    async def knowledge_agent(state: SupportState) -> dict[str, Any]:
        retrieval = await tools.search_knowledge(state["ticket"]["text"], state.get("query_embedding"), limit=3)
        articles = retrieval.get("articles", [])
        confidence = float(retrieval.get("confidence", 0.0))
        logger.emit("knowledge_retrieval", state["ticket"]["thread_id"], confidence=confidence, article_titles=[article["title"] for article in articles])
        return {
            "articles": articles,
            "confidence": confidence,
            "messages": [AIMessage(name="knowledge_agent", content=f"Retrieved {len(articles)} articles with confidence {confidence:.2f}.")],
        }

    async def supervisor_agent(state: SupportState) -> dict[str, Any]:
        ticket = state["ticket"]
        classification = state["classification"]
        age_hours = _age_hours(ticket["received_at"])
        route, reason = "resolution", "Grounded knowledge is available and no account operation is needed."
        if "refund" in ticket["text"].lower():
            route, reason = "escalation", "Refund requests require a human support lead approval."
        elif not state["ticket_record"]["customer_exists"]:
            route, reason = "escalation", "The customer identifier is not present in CultPass."
        elif classification["urgency"] == "urgent" and classification["complexity"] == "high":
            route, reason = "escalation", "Urgent high complexity cases require a human specialist."
        elif classification["required_tools"]:
            route, reason = "operations", "Classification requires validated CultPass account data or an allowed action."
        elif state.get("confidence", 0.0) < KNOWLEDGE_CONFIDENCE_THRESHOLD:
            route, reason = "escalation", "No sufficiently relevant knowledge article was found."
        elif age_hours > 48 and classification["sentiment"] == "frustrated":
            route, reason = "escalation", "An aged frustrated ticket is prioritized for human follow up."
        logger.emit("supervisor_route", ticket["thread_id"], route=route, reason=reason, age_hours=round(age_hours, 2), metadata={"urgency": ticket["urgency"], "channel": ticket["channel"], "complexity": classification["complexity"]})
        return {"route": route, "routing_reason": reason, "messages": [AIMessage(name="supervisor_agent", content=f"Route: {route}. {reason}")]}

    async def operations_agent(state: SupportState) -> dict[str, Any]:
        ticket = state["ticket"]
        classification = state["classification"]
        usage: list[dict[str, Any]] = []
        if "lookup_customer_context" in classification["required_tools"]:
            result = await tools.lookup_customer_context(ticket["external_user_id"])
            usage.append({"tool": "lookup_customer_context", "input": {"external_user_id": ticket["external_user_id"]}, "result": result})
        if "manage_subscription" in classification["required_tools"]:
            result = await tools.manage_subscription(ticket["external_user_id"], classification["requested_action"])
            usage.append({"tool": "manage_subscription", "input": {"external_user_id": ticket["external_user_id"], "action": classification["requested_action"]}, "result": result})
        for item in usage:
            logger.emit("tool_usage", ticket["thread_id"], tool=item["tool"], ok=item["result"].get("ok", False), result=item["result"])
        return {"tool_usage": usage, "messages": [AIMessage(name="operations_agent", content=f"Completed {len(usage)} MCP tool calls.")]}

    async def post_operations_supervisor(state: SupportState) -> dict[str, Any]:
        failures = [item for item in state.get("tool_usage", []) if not item["result"].get("ok")]
        account_is_blocked = any(
            item["result"].get("customer", {}).get("is_blocked", False)
            for item in state.get("tool_usage", [])
            if item["tool"] == "lookup_customer_context"
        )
        if account_is_blocked:
            reason = "The customer account is blocked and needs a human review."
            route = "escalation"
        elif failures:
            reason = failures[0]["result"].get("error", "A support operation could not complete.")
            route = "escalation"
        elif state.get("confidence", 0.0) < KNOWLEDGE_CONFIDENCE_THRESHOLD:
            reason = "No sufficiently relevant knowledge article was found after the support operation."
            route = "escalation"
        else:
            reason = "Required support operation completed successfully."
            route = "resolution"
        logger.emit("post_operation_route", state["ticket"]["thread_id"], route=route, reason=reason)
        return {"route": route, "routing_reason": reason, "messages": [AIMessage(name="supervisor_agent", content=f"After operations: {route}.")]}

    async def resolution_agent(state: SupportState) -> dict[str, Any]:
        draft = await decision_model.compose(
            state["ticket"], state["classification"], state["articles"], state.get("memories", []), state.get("tool_usage", []),
        )
        result = draft.model_dump()
        logger.emit("resolution", state["ticket"]["thread_id"], cited_article_titles=result["cited_article_titles"], tool_count=len(state.get("tool_usage", [])))
        return {
            "response": result["answer"], "cited_article_titles": result["cited_article_titles"],
            "preference_facts": result["preference_facts"], "outcome": "resolved",
            "messages": [AIMessage(name="resolution_agent", content=result["answer"])],
        }

    async def grounding_validation_agent(state: SupportState) -> dict[str, Any]:
        """Reject a draft unless every citation is one of the retrieved articles."""
        available_titles = {article["title"] for article in state.get("articles", [])}
        cited_titles = set(state.get("cited_article_titles", []))
        unsupported_titles = sorted(cited_titles - available_titles)
        if not cited_titles:
            reason = "The resolution draft did not cite a retrieved knowledge article."
            route = "escalation"
            next_node = "escalation"
        elif unsupported_titles:
            reason = f"The resolution draft cited evidence that was not retrieved: {', '.join(unsupported_titles)}."
            route = "escalation"
            next_node = "escalation"
        else:
            reason = "Every resolution citation was verified against retrieved knowledge."
            route = "resolution"
            next_node = "persist_memory"
        logger.emit(
            "grounding_validation", state["ticket"]["thread_id"], route=route, next_node=next_node,
            cited_article_titles=sorted(cited_titles), unsupported_titles=unsupported_titles,
        )
        return {
            "route": route,
            "next_node": next_node,
            "routing_reason": reason,
            "messages": [AIMessage(name="grounding_validation_agent", content=f"Grounding validation: {route}. {reason}")],
        }

    async def escalation_agent(state: SupportState) -> dict[str, Any]:
        draft = await decision_model.escalate(
            state["ticket"], state["classification"], state["routing_reason"], state.get("articles", []), state.get("tool_usage", []),
        )
        result = draft.model_dump()
        logger.emit("escalation", state["ticket"]["thread_id"], reason=result["reason"], priority=result["priority"])
        return {
            "response": result["summary"], "cited_article_titles": [article["title"] for article in state.get("articles", [])],
            "preference_facts": [], "escalation_reason": result["reason"], "outcome": "escalated",
            "messages": [AIMessage(name="escalation_agent", content=result["summary"])],
        }

    async def persist_memory_agent(state: SupportState) -> dict[str, Any]:
        ticket = state["ticket"]
        record = state["ticket_record"]
        append_agent_message(record["ticket_id"], state["response"])
        memory_id = store_interaction(
            record["core_user_id"], record["ticket_id"], state["classification"]["category"], ticket["text"],
            state["response"], state["outcome"], state.get("cited_article_titles", []), state.get("tool_usage", []),
            state.get("preference_facts", []), state.get("query_embedding"),
        )
        logger.emit("final_outcome", ticket["thread_id"], ticket_id=record["ticket_id"], outcome=state["outcome"], memory_id=memory_id)
        return {"messages": [AIMessage(name="persist_memory_agent", content=f"Persisted interaction memory {memory_id}.")]}

    graph = StateGraph(SupportState)
    graph.add_node("intake_context", intake_and_context_agent)
    graph.add_node("classifier", classifier_agent)
    graph.add_node("knowledge", knowledge_agent)
    graph.add_node("supervisor", supervisor_agent)
    graph.add_node("operations", operations_agent)
    graph.add_node("post_operations_supervisor", post_operations_supervisor)
    graph.add_node("resolution", resolution_agent)
    graph.add_node("grounding_validation", grounding_validation_agent)
    graph.add_node("escalation", escalation_agent)
    graph.add_node("persist_memory", persist_memory_agent)
    graph.add_edge(START, "intake_context")
    graph.add_edge("intake_context", "classifier")
    graph.add_edge("classifier", "knowledge")
    graph.add_edge("knowledge", "supervisor")
    graph.add_conditional_edges("supervisor", lambda state: state["route"], {"operations": "operations", "resolution": "resolution", "escalation": "escalation"})
    graph.add_edge("operations", "post_operations_supervisor")
    graph.add_conditional_edges("post_operations_supervisor", lambda state: state["route"], {"resolution": "resolution", "escalation": "escalation"})
    graph.add_edge("resolution", "grounding_validation")
    graph.add_conditional_edges(
        "grounding_validation", lambda state: state["next_node"],
        {"persist_memory": "persist_memory", "escalation": "escalation"},
    )
    graph.add_edge("escalation", "persist_memory")
    graph.add_edge("persist_memory", END)
    return graph.compile(checkpointer=MemorySaver())


def initial_state(ticket: dict[str, Any]) -> SupportState:
    history = [HumanMessage(content=item, name="customer_history") for item in ticket.get("history", [])]
    return {"ticket": ticket, "messages": [*history, HumanMessage(content=ticket["text"], name="customer")]}
