"""FastMCP server exposing safe CultPass support operations over stdio."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastmcp import FastMCP

from agentic.config import CORE_DB_PATH, CULTPASS_DB_PATH
from agentic.tools import services


mcp = FastMCP("CultPass Support Operations")


def _core_path() -> Path:
    return Path(os.getenv("UDA_HUB_CORE_DB", str(CORE_DB_PATH)))


def _cultpass_path() -> Path:
    return Path(os.getenv("UDA_HUB_CULTPASS_DB", str(CULTPASS_DB_PATH)))


@mcp.tool()
def search_knowledge(query: str, query_embedding: list[float] | None = None, limit: int = 3) -> dict[str, Any]:
    """Search CultPass support articles and return ranked evidence with confidence."""
    return services.search_knowledge(query, query_embedding, limit, _core_path())


@mcp.tool()
def lookup_customer_context(external_user_id: str) -> dict[str, Any]:
    """Fetch a customer, subscription, and reservation context using their CultPass id."""
    return services.lookup_customer_context(external_user_id, _cultpass_path())


@mcp.tool()
def manage_subscription(external_user_id: str, action: str) -> dict[str, Any]:
    """Safely pause or cancel a subscription. Refunds always require human escalation."""
    return services.manage_subscription(external_user_id, action, _cultpass_path())


if __name__ == "__main__":
    mcp.run(transport="stdio")
