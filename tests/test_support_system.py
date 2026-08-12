from __future__ import annotations

import asyncio
import inspect
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

import agentic.config as project_config
from agentic.config import CORE_DB_PATH, CULTPASS_DB_PATH, KNOWLEDGE_CONFIDENCE_THRESHOLD, PROJECT_ROOT, validate_live_configuration
from agentic.database import bootstrap_all, prepare_knowledge_embeddings
from agentic.embeddings import HashEmbeddingProvider
from agentic.observability import EventLogger
from agentic.runtime import LiveRuntime
from agentic.schemas import TicketInput
from agentic.tools.gateway import DirectToolGateway, MCPToolGateway
from agentic.tools import services
from agentic.workflow import build_workflow, initial_state
from tests.fakes import FakeDecisionModel, UnsupportedCitationDecisionModel


@pytest.fixture(autouse=True)
def seeded_databases():
    bootstrap_all(reset=True)
    asyncio.run(prepare_knowledge_embeddings(HashEmbeddingProvider()))


def make_graph(tmp_path: Path):
    return build_workflow(FakeDecisionModel(), HashEmbeddingProvider(), DirectToolGateway(), EventLogger(tmp_path / "events.jsonl"))


def invoke(graph, ticket: TicketInput):
    return asyncio.run(graph.ainvoke(initial_state(ticket.model_dump(mode="json")), config={"configurable": {"thread_id": ticket.thread_id}}))


def test_bootstrap_creates_required_tables_and_fourteen_articles():
    with sqlite3.connect(CORE_DB_PATH) as connection:
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        count = connection.execute("SELECT COUNT(*) FROM knowledge").fetchone()[0]
    assert {"accounts", "users", "tickets", "ticket_metadata", "ticket_messages", "knowledge", "interaction_memory"} <= tables
    assert count == 14


@pytest.mark.parametrize(("query", "expected_titles"), [
    ("password reset email for login", {"How to Handle Login Issues?"}),
    ("pause my membership plan", {"How to Cancel or Pause a Subscription", "Reactivating a Paused Subscription"}),
    ("show my QR code at entry", {"QR Code Entry at an Experience"}),
    ("my membership payment charge date", {"Payment and Billing Date Questions"}),
    ("the app keeps loading forever", {"App Performance and Loading Problems"}),
])
def test_retrieval_covers_diverse_support_topics(query: str, expected_titles: set[str]):
    result = services.search_knowledge(query, asyncio.run(HashEmbeddingProvider().embed(query)))
    assert result["ok"]
    assert result["confidence"] >= KNOWLEDGE_CONFIDENCE_THRESHOLD
    assert result["articles"][0]["title"] in expected_titles


def test_semantic_retrieval_returns_relevant_login_article():
    query = "password reset email never arrives for login"
    result = services.search_knowledge(query, asyncio.run(HashEmbeddingProvider().embed(query)))
    assert result["ok"]
    assert result["confidence"] >= KNOWLEDGE_CONFIDENCE_THRESHOLD
    assert result["articles"][0]["title"] == "How to Handle Login Issues?"


def test_tools_validate_errors_and_subscription_action():
    assert not services.lookup_customer_context("unknown")["ok"]
    assert not services.manage_subscription("f556c0", "refund")["ok"]
    result = services.manage_subscription("f556c0", "pause")
    assert result == {"ok": True, "action": "pause", "new_status": "paused", "customer": "Bob Stone"}
    assert not services.manage_subscription("a4ab87", "pause")["ok"]


def test_fastmcp_gateway_exposes_the_real_customer_tool():
    async def run_check():
        gateway = MCPToolGateway()
        await gateway.start()
        return await gateway.lookup_customer_context("f556c0")

    result = asyncio.run(run_check())
    assert result["ok"]
    assert result["customer"]["name"] == "Bob Stone"


def test_graph_resolves_and_records_tool_usage(tmp_path: Path):
    graph = make_graph(tmp_path)
    result = invoke(graph, TicketInput(external_user_id="f556c0", text="Please pause my subscription.", channel="crm", thread_id="pause_case"))
    assert result["route"] == "resolution"
    assert result["outcome"] == "resolved"
    assert any(item["tool"] == "manage_subscription" for item in result["tool_usage"])
    names = {message.name for message in result["messages"]}
    assert {"intake_context_agent", "classifier_agent", "knowledge_agent", "supervisor_agent", "operations_agent", "resolution_agent", "persist_memory_agent"} <= names
    history = list(graph.get_state_history({"configurable": {"thread_id": "pause_case"}}))
    assert history and len(result["messages"]) >= 6


def test_graph_escalates_when_no_article_matches(tmp_path: Path):
    graph = make_graph(tmp_path)
    result = invoke(graph, TicketInput(external_user_id="f556c0", text="Please repair the elevator in my apartment building.", channel="social", urgency="high", thread_id="unknown_case"))
    assert result["route"] == "escalation"
    assert result["outcome"] == "escalated"
    assert "knowledge article" in result["escalation_reason"]
    assert "escalation_agent" in {message.name for message in result["messages"]}


def test_grounding_validation_escalates_unsupported_citations(tmp_path: Path):
    graph = build_workflow(
        UnsupportedCitationDecisionModel(), HashEmbeddingProvider(), DirectToolGateway(), EventLogger(tmp_path / "events.jsonl"),
    )
    result = invoke(graph, TicketInput(
        external_user_id="f556c0", text="I cannot login because the password reset email is missing.", thread_id="invalid_citation",
    ))
    names = {message.name for message in result["messages"]}
    assert result["route"] == "escalation"
    assert result["outcome"] == "escalated"
    assert "not retrieved" in result["escalation_reason"]
    assert "grounding_validation_agent" in names
    assert "escalation_agent" in names


def test_graph_escalates_refunds_and_urgent_complex_cases(tmp_path: Path):
    graph = make_graph(tmp_path)
    refund = invoke(graph, TicketInput(external_user_id="f556c0", text="I need a refund for my membership.", thread_id="refund_case"))
    outage = invoke(graph, TicketInput(external_user_id="f556c0", text="There is a major app outage and I need urgent help.", urgency="urgent", thread_id="outage_case"))
    assert refund["route"] == "escalation"
    assert "approval" in refund["escalation_reason"]
    assert outage["route"] == "escalation"
    assert "Urgent high complexity" in outage["escalation_reason"]


def test_blocked_accounts_and_failed_operations_are_escalated(tmp_path: Path):
    graph = make_graph(tmp_path)
    blocked = invoke(graph, TicketInput(external_user_id="a4ab87", text="My blocked account needs help.", thread_id="blocked_case"))
    failed_pause = invoke(graph, TicketInput(external_user_id="a4ab87", text="Please pause my subscription.", thread_id="blocked_pause_case"))
    assert blocked["route"] == "escalation"
    assert "blocked" in blocked["escalation_reason"]
    assert failed_pause["route"] == "escalation"
    assert "blocked" in failed_pause["escalation_reason"]


def test_long_term_memory_is_recalled_from_new_session(tmp_path: Path):
    graph = make_graph(tmp_path)
    first = TicketInput(external_user_id="f556c0", text="I cannot login because the password reset email is missing.", thread_id="first_session")
    second = TicketInput(external_user_id="f556c0", text="I cannot login because the password reset email is missing.", thread_id="new_session")
    invoke(graph, first)
    result = invoke(graph, second)
    assert result["memories"]
    assert "previous support context" in result["response"]


def test_short_term_history_and_ticket_history_are_inspectable(tmp_path: Path):
    graph = make_graph(tmp_path)
    ticket = TicketInput(
        external_user_id="f556c0",
        text="I cannot login because the password reset email is missing.",
        history=["I already checked my spam folder."],
        thread_id="same_session",
    )
    result = invoke(graph, ticket)
    names = [message.name for message in result["messages"]]
    contents = [message.content for message in result["messages"]]
    history = list(graph.get_state_history({"configurable": {"thread_id": "same_session"}}))
    assert "customer_history" in names
    assert "I already checked my spam folder." in contents
    assert history
    assert "current session context" in result["response"]


def test_running_runtime_reuses_thread_context_and_inspection(tmp_path: Path):
    runtime = LiveRuntime(make_graph(tmp_path))

    async def run_session():
        first, _ = await runtime.run_ticket_with_state(TicketInput(
            external_user_id="f556c0", text="I cannot login because the password reset email is missing.", thread_id="runtime_session",
        ))
        second, state = await runtime.run_ticket_with_state(TicketInput(
            external_user_id="f556c0", text="I cannot login because the password reset email is missing.", thread_id="runtime_session",
        ))
        return first, second, state

    _, second, state = asyncio.run(run_session())
    inspection = runtime.inspect_thread("runtime_session")
    history_contents = [message.content for message in state["messages"] if message.name == "customer_history"]
    assert any("password reset email" in str(content) for content in history_contents)
    assert second.route == "resolution"
    assert "current session context" in second.response
    assert inspection["state_steps"] >= 2
    assert "resolution_agent" in inspection["message_names"]


def test_events_are_structured_and_searchable(tmp_path: Path):
    event_path = tmp_path / "events.jsonl"
    graph = build_workflow(FakeDecisionModel(), HashEmbeddingProvider(), DirectToolGateway(), EventLogger(event_path))
    invoke(graph, TicketInput(external_user_id="f556c0", text="Please pause my subscription.", thread_id="log_case"))
    events = [json.loads(line) for line in event_path.read_text().splitlines()]
    names = {event["event"] for event in events}
    assert {"ticket_intake", "classification", "knowledge_retrieval", "supervisor_route", "tool_usage", "resolution", "grounding_validation", "final_outcome"} <= names
    assert all({"timestamp", "thread_id", "event"} <= event.keys() for event in events)


def test_logs_redact_api_key_shaped_values_and_live_configuration_is_safe(tmp_path: Path, monkeypatch):
    example_key = "s" + "k-example-secret"
    monkeypatch.setenv("OPENAI_API_KEY", example_key)
    monkeypatch.setattr(project_config, "OPENAI_BASE_URL", "https://provider.example/v1")
    path = tmp_path / "events.jsonl"
    EventLogger(path).emit("exception", "redaction", detail=f"received {example_key} from upstream")
    assert example_key not in path.read_text()
    settings = validate_live_configuration()
    assert settings["model"] == "gpt-5.6-luna"
    assert "OPENAI_API_KEY" not in settings
    assert settings["base_url_configured"] == "true"


def test_live_model_adapter_uses_responses_and_structured_contracts():
    source = inspect.getsource(__import__("agentic.agents.decision", fromlist=["OpenAIDecisionModel"]))
    assert "model=model_name" in source
    assert "use_responses_api=True" in source
    assert "base_url=base_url or None" in source
    assert source.count("with_structured_output") == 3


def test_cli_help_and_bootstrap_are_available():
    help_result = subprocess.run([sys.executable, "03_agentic_app.py", "--help"], cwd=PROJECT_ROOT, text=True, capture_output=True, check=True)
    bootstrap_result = subprocess.run([sys.executable, "03_agentic_app.py", "--bootstrap"], cwd=PROJECT_ROOT, text=True, capture_output=True, check=True)
    assert "--interactive" in help_result.stdout
    assert json.loads(bootstrap_result.stdout)["knowledge_articles"] == "14"


def test_custom_graph_and_project_paths_have_no_external_or_prebuilt_dependency():
    source = inspect.getsource(__import__("agentic.workflow", fromlist=["build_workflow"]))
    assert "create_react_agent" not in source
    assert "langgraph.prebuilt" not in source
    assert not (PROJECT_ROOT / "solution").exists()
    source_files = [
        PROJECT_ROOT / "03_agentic_app.py",
        PROJECT_ROOT / "README.md",
        *PROJECT_ROOT.joinpath("agentic").rglob("*.py"),
        *PROJECT_ROOT.joinpath("agentic").rglob("*.md"),
        *PROJECT_ROOT.joinpath("data").rglob("*.py"),
        *PROJECT_ROOT.joinpath("scripts").rglob("*.py"),
        *PROJECT_ROOT.glob("*.ipynb"),
    ]
    external_prefix = "/" + "Users/"
    assert all(external_prefix not in path.read_text() for path in source_files)


def test_missing_customer_is_escalated(tmp_path: Path):
    graph = make_graph(tmp_path)
    result = invoke(graph, TicketInput(external_user_id="not_real", text="I cannot login and need a password reset.", thread_id="missing_customer"))
    assert result["route"] == "escalation"
    assert "identifier" in result["escalation_reason"]
