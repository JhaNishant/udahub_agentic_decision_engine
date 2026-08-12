"""SQLAlchemy models owned by the UDA Hub application database."""

from __future__ import annotations

import enum

from sqlalchemy import Column, DateTime, Enum, ForeignKey, String, Text, UniqueConstraint
from sqlalchemy.orm import declarative_base, relationship
from sqlalchemy.sql import func


Base = declarative_base()


class Account(Base):
    __tablename__ = "accounts"

    account_id = Column(String, primary_key=True)
    account_name = Column(String, nullable=False)
    created_at = Column(DateTime, default=func.now())
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())

    users = relationship("User", back_populates="account")
    tickets = relationship("Ticket", back_populates="account")
    knowledge_articles = relationship("Knowledge", back_populates="account")


class User(Base):
    __tablename__ = "users"

    user_id = Column(String, primary_key=True)
    account_id = Column(String, ForeignKey("accounts.account_id"), nullable=False)
    external_user_id = Column(String, nullable=False)
    user_name = Column(String, nullable=False)
    created_at = Column(DateTime, default=func.now())
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())

    account = relationship("Account", back_populates="users")
    tickets = relationship("Ticket", back_populates="user")
    memories = relationship("InteractionMemory", back_populates="user")

    __table_args__ = (UniqueConstraint("account_id", "external_user_id", name="uq_user_external_per_account"),)


class Ticket(Base):
    __tablename__ = "tickets"

    ticket_id = Column(String, primary_key=True)
    account_id = Column(String, ForeignKey("accounts.account_id"), nullable=False)
    user_id = Column(String, ForeignKey("users.user_id"), nullable=False)
    channel = Column(String, nullable=False)
    created_at = Column(DateTime, default=func.now())

    account = relationship("Account", back_populates="tickets")
    user = relationship("User", back_populates="tickets")
    ticket_metadata = relationship("TicketMetadata", uselist=False, back_populates="ticket", cascade="all, delete-orphan")
    messages = relationship("TicketMessage", back_populates="ticket", cascade="all, delete-orphan")
    memories = relationship("InteractionMemory", back_populates="ticket")


class TicketMetadata(Base):
    __tablename__ = "ticket_metadata"

    ticket_id = Column(String, ForeignKey("tickets.ticket_id"), primary_key=True)
    status = Column(String, nullable=False)
    main_issue_type = Column(String)
    tags = Column(Text)
    created_at = Column(DateTime, default=func.now())
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())

    ticket = relationship("Ticket", back_populates="ticket_metadata")


class RoleEnum(enum.Enum):
    user = "user"
    agent = "agent"
    ai = "ai"
    system = "system"


class TicketMessage(Base):
    __tablename__ = "ticket_messages"

    message_id = Column(String, primary_key=True)
    ticket_id = Column(String, ForeignKey("tickets.ticket_id"), nullable=False)
    role = Column(Enum(RoleEnum, name="role_enum"), nullable=False)
    content = Column(Text, nullable=False)
    created_at = Column(DateTime, default=func.now())

    ticket = relationship("Ticket", back_populates="messages")


class Knowledge(Base):
    __tablename__ = "knowledge"

    article_id = Column(String, primary_key=True)
    account_id = Column(String, ForeignKey("accounts.account_id"), nullable=False)
    title = Column(String, nullable=False)
    content = Column(Text, nullable=False)
    tags = Column(Text, nullable=False)
    embedding = Column(Text)
    created_at = Column(DateTime, default=func.now())
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())

    account = relationship("Account", back_populates="knowledge_articles")


class InteractionMemory(Base):
    __tablename__ = "interaction_memory"

    memory_id = Column(String, primary_key=True)
    user_id = Column(String, ForeignKey("users.user_id"), nullable=False)
    ticket_id = Column(String, ForeignKey("tickets.ticket_id"), nullable=True)
    issue_category = Column(String, nullable=False)
    ticket_text = Column(Text, nullable=False)
    resolution = Column(Text, nullable=False)
    outcome = Column(String, nullable=False)
    cited_articles = Column(Text, nullable=False, default="[]")
    tool_usage = Column(Text, nullable=False, default="[]")
    preference_facts = Column(Text, nullable=False, default="[]")
    embedding = Column(Text)
    created_at = Column(DateTime, default=func.now())

    user = relationship("User", back_populates="memories")
    ticket = relationship("Ticket", back_populates="memories")


class RoutingExperiment(Base):
    __tablename__ = "routing_experiments"

    experiment_id = Column(String, primary_key=True)
    strategy = Column(String, nullable=False)
    fixture_name = Column(String, nullable=False)
    expected_route = Column(String, nullable=False)
    actual_route = Column(String, nullable=False)
    confidence = Column(String, nullable=False)
    created_at = Column(DateTime, default=func.now())
