"""Idempotent database bootstrap and persistent interaction helpers."""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from agentic.config import ACCOUNT_ID, ACCOUNT_NAME, ARTICLES_PATH, CORE_DB_PATH, CULTPASS_DB_PATH, EXPERIENCES_PATH, USERS_PATH
from agentic.embeddings import EmbeddingProvider
from data.models import cultpass, udahub


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _reset_path(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()


def seed_cultpass_database(path: Path = CULTPASS_DB_PATH, reset: bool = True) -> Path:
    if reset:
        _reset_path(path)
    engine = create_engine(f"sqlite:///{path}")
    cultpass.Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    with Session.begin() as session:
        if session.query(cultpass.User).count():
            return path
        experiences = _read_jsonl(EXPERIENCES_PATH)
        users = _read_jsonl(USERS_PATH)
        experience_records = [
            cultpass.Experience(
                experience_id=f"exp{index:03d}",
                title=item["title"],
                description=item["description"],
                location=item["location"],
                when=datetime.now(timezone.utc) + timedelta(days=index + 1),
                slots_available=8 + index,
                is_premium=index % 2 == 0,
            )
            for index, item in enumerate(experiences)
        ]
        session.add_all(experience_records)
        for index, item in enumerate(users):
            session.add(cultpass.User(user_id=item["id"], full_name=item["name"], email=item["email"], is_blocked=item["is_blocked"]))
            session.add(cultpass.Subscription(
                subscription_id=f"sub{index:03d}", user_id=item["id"],
                status="active" if index in {1, 2, 4, 5} else "cancelled",
                tier="premium" if index % 2 else "basic", monthly_quota=4,
                started_at=datetime.now(timezone.utc) - timedelta(days=30 + index),
            ))
        session.add(cultpass.Reservation(reservation_id="res001", user_id="f556c0", experience_id="exp001", status="confirmed"))
        session.add(cultpass.Reservation(reservation_id="res002", user_id="88382b", experience_id="exp003", status="confirmed"))
    return path


def seed_core_database(path: Path = CORE_DB_PATH, reset: bool = True) -> Path:
    if reset:
        _reset_path(path)
    engine = create_engine(f"sqlite:///{path}")
    udahub.Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    with Session.begin() as session:
        if session.query(udahub.Account).count():
            return path
        session.add(udahub.Account(account_id=ACCOUNT_ID, account_name=ACCOUNT_NAME))
        for item in _read_jsonl(ARTICLES_PATH):
            session.add(udahub.Knowledge(
                article_id=str(uuid.uuid4()), account_id=ACCOUNT_ID, title=item["title"],
                content=item["content"], tags=item["tags"],
            ))
    return path


def bootstrap_all(reset: bool = True) -> dict[str, str]:
    cultpass_path = seed_cultpass_database(reset=reset)
    core_path = seed_core_database(reset=reset)
    return {"cultpass_db": str(cultpass_path), "udahub_db": str(core_path), "knowledge_articles": str(len(_read_jsonl(ARTICLES_PATH)))}


async def prepare_knowledge_embeddings(provider: EmbeddingProvider, core_path: Path = CORE_DB_PATH) -> int:
    engine = create_engine(f"sqlite:///{core_path}")
    Session = sessionmaker(bind=engine)
    updated = 0
    with Session.begin() as session:
        articles = session.query(udahub.Knowledge).all()
        for article in articles:
            if not article.embedding:
                article.embedding = json.dumps(await provider.embed(f"{article.title}\n{article.tags}\n{article.content}"))
                updated += 1
    return updated


def core_session(core_path: Path = CORE_DB_PATH) -> Session:
    return sessionmaker(bind=create_engine(f"sqlite:///{core_path}"))()


def serialize_memory(memory: udahub.InteractionMemory) -> dict[str, Any]:
    return {
        "memory_id": memory.memory_id,
        "category": memory.issue_category,
        "ticket_text": memory.ticket_text,
        "resolution": memory.resolution,
        "outcome": memory.outcome,
        "preference_facts": json.loads(memory.preference_facts or "[]"),
        "created_at": memory.created_at.isoformat() if memory.created_at else None,
    }
