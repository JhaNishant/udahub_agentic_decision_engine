# UDA Hub Agentic Decision Engine

UDA Hub is an autonomous support engine that reasons across customer tickets, knowledge, tools, and memory. It resolves grounded requests, completes safe account actions, and creates clear human handoffs when automation is not the right choice.

## What it does

1. Receives natural language tickets from chat, email, social, and CRM channels.
2. Classifies the issue, urgency, sentiment, complexity, and required support action with GPT 5.6 Luna.
3. Retrieves the most relevant CultPass support articles through semantic search.
4. Calls FastMCP tools for customer context, reservations, and allowed subscription actions.
5. Responds only from retrieved knowledge, verifies every cited source against the retrieved articles, and escalates low confidence or unsafe cases.
6. Preserves session state with `thread_id` and recalls similar prior interactions across sessions.
7. Records structured decisions, routes, tool activity, confidence, and final outcomes.

## Run the project

Validated with Python 3.14.6.

1. Create the environment and install the pinned packages.

```bash
python -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

2. Copy `.env.example` to `.env`, then set the `OPENAI_API_KEY` and `OPENAI_BASE_URL` shown in your Vocareum AI panel. Vocareum provides an OpenAI compatible endpoint, so the application sends requests through that endpoint using your Vocareum credential. Keep `.env` private.

3. Initialize the deterministic local CultPass and UDA Hub databases.

```bash
.venv/bin/python 03_agentic_app.py --bootstrap
```

4. Run one live ticket. The `--inspect` flag prints the session route, message stages, and tool use.

```bash
.venv/bin/python 03_agentic_app.py --ticket "I cannot log in and my password reset email never arrived." --customer f556c0 --inspect
```

5. Use interactive mode for a continuing customer session, or run the complete live demonstration.

```bash
.venv/bin/python 03_agentic_app.py --interactive
.venv/bin/python 03_agentic_app.py --demo
```

The CLI accepts `--customer`, `--channel` (`chat`, `email`, `social`, or `crm`), `--urgency`, and `--thread`. Reuse a `--thread` value to inspect one LangGraph session; new threads still receive related long term customer memory.

## Database setup

The CLI bootstrap is the normal setup path. The executable setup notebooks provide the same deterministic initialization in notebook form:

```bash
.venv/bin/jupyter nbconvert --to notebook --execute --inplace cultpass_database_setup.ipynb
.venv/bin/jupyter nbconvert --to notebook --execute --inplace udahub_database_setup.ipynb
```

The CLI bootstrap and notebooks create deterministic local databases. Source data contains fourteen diverse support articles across access, billing, subscriptions, reservations, account management, event entry, and technical support.

## How retrieval works

The knowledge base works like a small library. The agent can only answer from books it has opened.

Each support article and incoming ticket receives an embedding. The FastMCP knowledge tool combines semantic similarity with relevant term coverage, returns the best three articles, and produces a confidence score. A score below the configured threshold, `0.62` by default, sends the case to a human instead of guessing.

The same embedding process stores and finds previous resolved interactions. A new customer session can use relevant prior context without mixing its short term conversation state with another thread.

## Architecture and tools

Read [the architecture](agentic/design/architecture.md) for the supervisor graph, Mermaid diagram, agent responsibilities, input and output state, memory, tool contracts, and failure paths. [Capability evidence](agentic/design/capability_evidence.md) links each delivered behavior to code, tests, and runnable proof. [Delivery verification](agentic/design/verification_checklist.md) maps every required behavior to inspectable evidence.

The local FastMCP server exposes:

1. `search_knowledge`
2. `lookup_customer_context`
3. `manage_subscription`

Subscription actions allow pause and cancellation only. Refund requests always go to a human specialist.

## Verification

```bash
.venv/bin/python -m pytest tests -q
.venv/bin/python scripts/evaluate_routing.py
.venv/bin/python scripts/run_live_smoke.py
```

The automated suite uses deterministic model and embedding doubles, so it does not spend API credit. The live smoke runner uses your configured key and writes a redacted passed or failed report to `examples/live_smoke_report.json`. It covers grounded login support, reservation lookup, subscription pause, an unsupported request escalation, and cross session memory recall.

## Dependencies

Direct runtime packages are pinned in `requirements.txt`: FastMCP 3.4.7, LangChain 1.3.15, LangGraph 1.2.11, LangChain OpenAI 1.4.3, LangChain MCP Adapters 0.3.2, SQLAlchemy 2.0.52, Pydantic 2.13.4, and Pytest 9.1.1.

## Layout

```text
agentic/       agents, graph, retrieval, memory, tools, and design
data/          compact source data and local database models
examples/      safe saved traces and redacted live verification report
scripts/       routing comparison and bounded live smoke runner
tests/         automated behavior checks
```

Generated databases, logs, caches, virtual environments, and secrets stay out of version control.
