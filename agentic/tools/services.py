"""Database services behind the MCP tools. Agents never issue SQL directly."""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from agentic.config import ACCOUNT_ID, CORE_DB_PATH, CULTPASS_DB_PATH
from agentic.embeddings import cosine_similarity
from data.models import cultpass, udahub


STOP_TERMS = {
    "a", "again", "am", "an", "and", "are", "because", "can", "cannot", "for", "i", "in", "is", "it", "me",
    "missing", "my", "never", "of", "or", "please", "ready", "still", "the", "to", "until", "use", "we", "what",
    "where", "with", "you", "your",
}

TERM_ALIASES = {
    "arrived": "arrive",
    "cancelled": "cancel",
    "cancellation": "cancelation",
    "log": "login",
    "membership": "subscription",
    "paused": "pause",
}


def _session(path: Path):
    return sessionmaker(bind=create_engine(f"sqlite:///{path}"))()


def _terms(value: str) -> set[str]:
    return {
        TERM_ALIASES.get(term, term)
        for term in re.findall(r"[a-z0-9]+", value.lower())
        if term not in STOP_TERMS
    }


def search_knowledge(query: str, query_embedding: list[float] | None, limit: int = 3, core_path: Path = CORE_DB_PATH) -> dict[str, Any]:
    """Return the most relevant support articles and a normalized confidence score."""
    if not query.strip():
        return {"ok": False, "error": "query cannot be blank", "articles": [], "confidence": 0.0}
    session = _session(core_path)
    try:
        query_terms = _terms(query)
        candidates = []
        for article in session.query(udahub.Knowledge).filter_by(account_id=ACCOUNT_ID).all():
            title_tag_terms = _terms(f"{article.title} {article.tags}")
            content_terms = _terms(article.content)
            title_tag_coverage = len(query_terms & title_tag_terms) / max(1, len(query_terms))
            content_coverage = len(query_terms & content_terms) / max(1, len(query_terms))
            lexical = 0.80 * title_tag_coverage + 0.20 * content_coverage
            semantic = 0.0
            if query_embedding and article.embedding:
                semantic = cosine_similarity(query_embedding, json.loads(article.embedding))
            # Embedding similarity handles paraphrases; support vocabulary in titles and
            # tags is strong explicit evidence. The blended score remains normalized and
            # prevents a relevant named policy from being rejected by a conservative raw
            # cosine value returned through a compatible embedding endpoint.
            score = max(semantic, min(1.0, 0.45 * semantic + 1.05 * lexical)) if article.embedding and query_embedding else lexical
            candidates.append({
                "article_id": article.article_id,
                "title": article.title,
                "content": article.content,
                "tags": article.tags,
                "score": round(score, 4),
                "semantic_score": round(semantic, 4),
                "lexical_score": round(lexical, 4),
            })
        candidates.sort(key=lambda item: item["score"], reverse=True)
        selected = candidates[:limit]
        return {"ok": True, "articles": selected, "confidence": selected[0]["score"] if selected else 0.0}
    finally:
        session.close()


def lookup_customer_context(external_user_id: str, cultpass_path: Path = CULTPASS_DB_PATH) -> dict[str, Any]:
    if not external_user_id.strip():
        return {"ok": False, "error": "external_user_id cannot be blank"}
    session = _session(cultpass_path)
    try:
        user = session.query(cultpass.User).filter_by(user_id=external_user_id).first()
        if not user:
            return {"ok": False, "error": "customer not found", "external_user_id": external_user_id}
        subscription = user.subscription
        reservations = [
            {"reservation_id": reservation.reservation_id, "status": reservation.status, "experience": reservation.experience.title}
            for reservation in user.reservations
        ]
        return {
            "ok": True,
            "customer": {"external_user_id": user.user_id, "name": user.full_name, "is_blocked": user.is_blocked},
            "subscription": {"status": subscription.status, "tier": subscription.tier, "monthly_quota": subscription.monthly_quota} if subscription else None,
            "reservations": reservations,
        }
    finally:
        session.close()


def manage_subscription(external_user_id: str, action: str, cultpass_path: Path = CULTPASS_DB_PATH) -> dict[str, Any]:
    if action not in {"pause", "cancel"}:
        return {"ok": False, "error": "only pause and cancel are supported", "action": action}
    session = _session(cultpass_path)
    try:
        user = session.query(cultpass.User).filter_by(user_id=external_user_id).first()
        if not user:
            return {"ok": False, "error": "customer not found"}
        if user.is_blocked:
            return {"ok": False, "error": "blocked accounts require a human review"}
        subscription = user.subscription
        if not subscription:
            return {"ok": False, "error": "subscription not found"}
        if subscription.status == "cancelled":
            return {"ok": False, "error": "subscription is already cancelled"}
        subscription.status = "paused" if action == "pause" else "cancelled"
        if action == "cancel":
            subscription.ended_at = datetime.now(timezone.utc)
        session.commit()
        return {"ok": True, "action": action, "new_status": subscription.status, "customer": user.full_name}
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def record_ticket(ticket: dict[str, Any], core_path: Path = CORE_DB_PATH, cultpass_path: Path = CULTPASS_DB_PATH) -> dict[str, Any]:
    """Create a core ticket record while preserving unknown customer tickets for escalation."""
    external = lookup_customer_context(ticket["external_user_id"], cultpass_path)
    customer_exists = bool(external.get("ok"))
    user_name = external.get("customer", {}).get("name", f"Unknown customer {ticket['external_user_id']}")
    session = _session(core_path)
    try:
        user = session.query(udahub.User).filter_by(account_id=ACCOUNT_ID, external_user_id=ticket["external_user_id"]).first()
        if not user:
            user = udahub.User(user_id=str(uuid.uuid4()), account_id=ACCOUNT_ID, external_user_id=ticket["external_user_id"], user_name=user_name)
            session.add(user)
            session.flush()
        ticket_id = str(uuid.uuid4())
        db_ticket = udahub.Ticket(ticket_id=ticket_id, account_id=ACCOUNT_ID, user_id=user.user_id, channel=ticket["channel"])
        metadata = udahub.TicketMetadata(ticket_id=ticket_id, status="open", tags=json.dumps({"urgency": ticket["urgency"], "received_at": ticket["received_at"]}))
        message = udahub.TicketMessage(message_id=str(uuid.uuid4()), ticket_id=ticket_id, role=udahub.RoleEnum.user, content=ticket["text"])
        session.add_all([db_ticket, metadata, message])
        session.commit()
        return {"ticket_id": ticket_id, "core_user_id": user.user_id, "customer_exists": customer_exists, "customer_name": user_name}
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def append_agent_message(ticket_id: str, content: str, core_path: Path = CORE_DB_PATH) -> None:
    session = _session(core_path)
    try:
        session.add(udahub.TicketMessage(message_id=str(uuid.uuid4()), ticket_id=ticket_id, role=udahub.RoleEnum.ai, content=content))
        session.commit()
    finally:
        session.close()


def find_long_term_memories(core_user_id: str, query_embedding: list[float] | None, core_path: Path = CORE_DB_PATH, limit: int = 3) -> list[dict[str, Any]]:
    session = _session(core_path)
    try:
        memories = []
        for memory in session.query(udahub.InteractionMemory).filter_by(user_id=core_user_id).all():
            score = cosine_similarity(query_embedding, json.loads(memory.embedding)) if query_embedding and memory.embedding else 0.0
            if score >= 0.35:
                memories.append({
                    "memory_id": memory.memory_id,
                    "category": memory.issue_category,
                    "resolution": memory.resolution,
                    "preference_facts": json.loads(memory.preference_facts or "[]"),
                    "score": round(score, 4),
                })
        return sorted(memories, key=lambda item: item["score"], reverse=True)[:limit]
    finally:
        session.close()


def store_interaction(
    core_user_id: str,
    ticket_id: str,
    category: str,
    ticket_text: str,
    resolution: str,
    outcome: str,
    cited_articles: list[str],
    tool_usage: list[dict[str, Any]],
    preference_facts: list[str],
    embedding: list[float] | None,
    core_path: Path = CORE_DB_PATH,
) -> str:
    session = _session(core_path)
    try:
        memory_id = str(uuid.uuid4())
        session.add(udahub.InteractionMemory(
            memory_id=memory_id, user_id=core_user_id, ticket_id=ticket_id, issue_category=category,
            ticket_text=ticket_text, resolution=resolution, outcome=outcome,
            cited_articles=json.dumps(cited_articles), tool_usage=json.dumps(tool_usage),
            preference_facts=json.dumps(preference_facts), embedding=json.dumps(embedding) if embedding else None,
        ))
        session.commit()
        return memory_id
    finally:
        session.close()
