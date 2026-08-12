# Delivery verification checklist

This checklist makes the evidence for each delivered behavior easy to inspect. Commands are run from the repository root with the configured virtual environment.

## Data and knowledge

| Required behavior | Evidence |
|---|---|
| Database setup notebook initializes local data | `cultpass_database_setup.ipynb`, `udahub_database_setup.ipynb`; execute with the commands in the root README. |
| Required account, user, ticket, metadata, message, and knowledge tables exist | `agentic/database.py`; `test_bootstrap_creates_required_tables_and_fourteen_articles`. |
| Ten new articles beyond the original four are present | `data/external/cultpass_articles.jsonl` contains fourteen articles; the bootstrap test asserts the count. |
| Articles span technical, billing, access, account, subscriptions, reservations, events, and entry | `test_retrieval_covers_diverse_support_topics`; `examples/knowledge_retrieval_trace.jsonl`. |
| Database operations complete successfully | Both executed notebooks, CLI bootstrap, and all database backed automated checks. |
| Direct retrieval is demonstrated | `search_knowledge` tests, saved knowledge trace, and live report source titles. |

## Architecture and routing

| Required behavior | Evidence |
|---|---|
| Design is a detailed Markdown artifact | `architecture.md`. |
| Visual graph is included | Mermaid diagram in `architecture.md`. |
| Each agent has a documented responsibility | Architecture responsibilities section covers intake, classifier, knowledge, supervisor, operations, resolution, grounding validation, escalation, and memory. |
| Information and decision flow is explained | Diagram, “How to read,” input and output, retrieval, memory, and failure handling sections. |
| Inputs and outputs are defined | `TicketInput` and `TicketOutcome` in `agentic/schemas.py`; architecture input and output section. |
| Standard architecture pattern is used | Supervisor pattern stated and implemented in `agentic/workflow.py`. |
| Implementation matches the documented graph | Architecture graph and `StateGraph` nodes and edges are aligned; `test_custom_graph_and_project_paths_have_no_external_or_prebuilt_dependency`. |
| At least four specialized agents exist | Nine named graph agents are present. |
| Agents connect through LangGraph | Custom `StateGraph`, explicit nodes, edges, and conditional edges in `workflow.py`. |
| State and message passing are present | Typed `SupportState`, LangGraph `add_messages`, and node messages. |
| Tickets are classified and routed | Structured classifier and Supervisor conditional routing. |
| Content and metadata affect routing | Text, channel, received date, urgency, sentiment, complexity, account state, requested tools, and confidence are used in the graph. |
| Classification directly controls at least one route | Required tools, urgency, and complexity from classification select operations or escalation. |
| Routing is demonstrable | Automated route tests, demo trace, and passed live report. |
| Routing follows the documented Supervisor design | `architecture.md` and custom graph use the same route stages. |

## Knowledge and tools

| Required behavior | Evidence |
|---|---|
| Relevant articles are retrieved from ticket content | Semantic plus title, tag, and body retrieval in `services.py`; diverse retrieval tests. |
| Customer responses are article grounded | Resolution prompt, exact citation schema, and `grounding_validation_agent`. |
| Different ticket types retrieve appropriate knowledge | Parameterized access, subscription, entry, billing, and technical retrieval checks. |
| No relevant knowledge escalates | `test_graph_escalates_when_no_article_matches`; live unsupported request scenario. |
| Confidence determines safe automation | Normalized retrieval score and the `0.62` Supervisor gate. |
| Successful retrieval and escalation are both demonstrated | Passed live report contains both resolution and escalation. |
| At least two support tools exist | `search_knowledge`, `lookup_customer_context`, and `manage_subscription` FastMCP tools. |
| Tools abstract CultPass database access | SQLAlchemy services are behind the MCP server and gateway; agents do not issue SQL. |
| Tools return structured results | Each service returns an `ok` field plus data or a structured error. |
| Tools validate and handle failures | Blank query, missing customer, blocked account, cancelled subscription, unsupported action, and refund paths are tested. |
| Tool calls are demonstrated | FastMCP test, graph tests, demo trace, and live report show context lookup and subscription pause. |
| Tools are integrated into the workflow | Operations Agent invokes only classified MCP tools and logs each call. |

## Memory, state, and workflow

| Required behavior | Evidence |
|---|---|
| Conversation history is persisted | `ticket_messages` and `interaction_memory` tables, with writes in `persist_memory_agent`. |
| Returning customer interactions are retrieved | `find_long_term_memories` and `test_long_term_memory_is_recalled_from_new_session`. |
| Historical context changes responses | Fake model memory test and live memory recall scenario with two retrieved memories. |
| Memory retrieval is demonstrated | Live `memory_seed` and `memory_recall` evidence. |
| State lasts across a multi step run | Shared `SupportState` travels through every graph node. |
| Thread inspection exposes messages and tool use | `LiveRuntime.inspect_thread` and session inspection tests. |
| Short term memory continues within one session | Reused compiled graph and `thread_id`; `test_running_runtime_reuses_thread_context_and_inspection`. |
| Long term memory spans sessions | Persistent semantic interaction retrieval and cross session tests. |
| Memory influences decisions | Memories are given to both classifier and resolution model calls. |
| End to end processing runs from input to final action | `03_agentic_app.py`, custom graph, live smoke runner, and passed report. |
| Flow includes classification, routing, retrieval, tools, resolution, and final action | The custom graph and pause live scenario cover every stage. |
| Sample tickets demonstrate the full flow | Saved demo trace, session trace, retrieval trace, and live report. |
| Edge cases and errors are handled | Tests cover unknown knowledge, refunds, blocked accounts, missing customers, unsafe action, urgent complex issue, and invalid citations. |
| Decisions, routes, tools, and outcomes are logged | JSON Lines events from every graph stage. |
| Logs are structured and searchable | One JSON object per line with timestamp, event, thread id, and structured payload; logging test. |
| Both resolution and escalation are shown | Passed live report contains both outcomes. |
| Tool integration is shown in the workflow | Live reservation lookup and subscription pause, plus graph and FastMCP checks. |

## Additional engineering depth

- Vocareum OpenAI compatible endpoint configuration for live decisions and embeddings.
- Structured LLM outputs for classification, resolution, and escalation.
- Responses API use with configurable model reasoning effort.
- Citation verification before a response can be returned.
- Secret redaction in structured runtime events.
- Offline routing comparison with accuracy and escalation rate.
- Root only paths, safe `.env.example`, and ignore rules for local generated artifacts.
