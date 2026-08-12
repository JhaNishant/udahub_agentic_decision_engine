# UDA Hub architecture

UDA Hub uses a Supervisor pattern. The Supervisor is the traffic controller. It does not solve a ticket itself. It receives evidence from specialized agents, then selects the safest next step.

```mermaid
flowchart LR
    I["Incoming ticket and metadata"] --> C["Intake and Context Agent"]
    C --> K["Classifier Agent"]
    K --> R["Knowledge Agent"]
    R --> S["Supervisor Agent"]
    S -->|"safe grounded answer"| A["Resolution Agent"]
    A --> G["Grounding Validation Agent"]
    G -->|"retrieved citations verified"| M["Persistent Memory Agent"]
    G -->|"missing or unsupported citation"| E["Escalation Agent"]
    S -->|"customer facts or plan action"| O["Operations Agent"]
    O --> S2["Post operation Supervisor"]
    S2 --> A
    S -->|"no evidence or unsafe case"| E["Escalation Agent"]
    S2 -->|"tool error or unsafe state"| E
    E --> M
    M --> F["Customer reply or human handoff"]

    R <--> T["FastMCP support tools"]
    O <--> T
    C <--> L["Session and long term memory"]
```

## How to read the diagram

Read it from left to right. Every ticket first gets a shared context, then a structured classification and evidence search. The Supervisor chooses the green path only when the evidence is strong enough. Otherwise it asks for verified account data or creates a human handoff.

The key idea is simple: the model decides the work, but it does not invent the facts. Articles and MCP tool results are the evidence it is allowed to use.

## Input and output

The input contract is a natural language ticket plus `external_user_id`, `channel`, `urgency`, `received_at`, optional conversation history, and `thread_id`. Channels are chat, email, social, and CRM.

The final output contains a ticket id, route, response or handoff summary, retrieval confidence, cited article titles, tool activity, and any escalation reason.

## Agents and responsibilities

1. **Intake and Context Agent** validates the input, persists the ticket and first message, creates the query embedding, and finds related interactions from earlier sessions.

2. **Classifier Agent** uses `gpt-5.6-luna` to produce issue category, urgency, sentiment, complexity, required tools, requested allowed action, and a routing rationale.

3. **Knowledge Agent** calls `search_knowledge` through FastMCP. It returns the best three support articles and a normalized semantic confidence score.

4. **Supervisor Agent** uses classification, channel, urgency, age, sentiment, complexity, account state, tool requirement, and confidence to choose operations, resolution, or escalation.

5. **Operations Agent** calls only the MCP tools named by the Classifier. It can look up customer context and pause or cancel an eligible subscription. Refunds are deliberately excluded and escalate.

6. **Resolution Agent** uses `gpt-5.6-luna` to produce a customer response. It must cite supplied articles and cannot make policy claims outside them.

7. **Grounding Validation Agent** verifies that every response citation exactly matches a retrieved article. Missing or invented citations are never returned to the customer; they create a human handoff instead.

8. **Escalation Agent** uses `gpt-5.6-luna` to create a concise human ready handoff with the issue, urgency, evidence, attempted operations, and reason.

9. **Persistent Memory Agent** records the final outcome, article sources, tool use, preference facts, and ticket embedding for future retrieval.

## Retrieval and confidence

Knowledge and long term memory use the embedding endpoint supplied by Vocareum in live runs. Article records retain their embeddings in the local UDA Hub database. The knowledge tool gives article titles and tags more weight than body text when it measures exact support vocabulary, then blends that evidence with semantic similarity into a score from zero to one.

`0.62` is the minimum confidence for automated resolution. Below that value, or with no article, UDA Hub escalates. This protects the rule that customer facing guidance is article grounded.

The test suite substitutes a deterministic hash embedding only to avoid spending API credit. It is never selected in the live application.

## Memory and inspection

Short term memory is the LangGraph checkpointer keyed by `thread_id`. Calling `graph.get_state_history` exposes the messages, routing decisions, and tool usage for that session.

Long term memory is the `interaction_memory` table. A new thread retrieves semantically related prior resolutions before the Classifier and Resolution Agents run. This lets the response use a relevant customer preference or previously successful guidance without confusing two separate sessions.

## Tool contracts and failure handling

| MCP tool | Input | Structured result | Safe failure |
|---|---|---|---|
| `search_knowledge` | query, optional embedding, limit | ranked article records and confidence | blank query returns an error and no articles |
| `lookup_customer_context` | CultPass customer id | customer, subscription, reservations, blocked state | missing customer returns an error for escalation |
| `manage_subscription` | customer id and pause or cancel | updated subscription status | blocked account, missing subscription, unsupported action, and refund requests do not change data |

Every node writes a JSON Lines event. The event includes intake, memory retrieval, classification, route, retrieval score, tool invocation, resolution, grounding validation, escalation, and final outcome. Runtime exceptions surface to the caller and leave structured evidence up to the last successful event.
