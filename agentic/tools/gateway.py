"""Async gateway used by the graph to invoke the FastMCP support tools."""

from __future__ import annotations

import sys
import json
from pathlib import Path
from typing import Any, Protocol

from agentic.config import CORE_DB_PATH, CULTPASS_DB_PATH, PROJECT_ROOT
from agentic.tools import services


class SupportToolGateway(Protocol):
    async def search_knowledge(self, query: str, query_embedding: list[float] | None, limit: int = 3) -> dict[str, Any]: ...
    async def lookup_customer_context(self, external_user_id: str) -> dict[str, Any]: ...
    async def manage_subscription(self, external_user_id: str, action: str) -> dict[str, Any]: ...


class DirectToolGateway:
    """Database gateway for tests. Production uses the MCP gateway below."""

    def __init__(self, core_path: Path = CORE_DB_PATH, cultpass_path: Path = CULTPASS_DB_PATH) -> None:
        self.core_path = core_path
        self.cultpass_path = cultpass_path

    async def search_knowledge(self, query: str, query_embedding: list[float] | None, limit: int = 3) -> dict[str, Any]:
        return services.search_knowledge(query, query_embedding, limit, self.core_path)

    async def lookup_customer_context(self, external_user_id: str) -> dict[str, Any]:
        return services.lookup_customer_context(external_user_id, self.cultpass_path)

    async def manage_subscription(self, external_user_id: str, action: str) -> dict[str, Any]:
        return services.manage_subscription(external_user_id, action, self.cultpass_path)


class MCPToolGateway:
    """Production gateway that loads all support operations from FastMCP over stdio."""

    def __init__(self, core_path: Path = CORE_DB_PATH, cultpass_path: Path = CULTPASS_DB_PATH) -> None:
        self.core_path = core_path
        self.cultpass_path = cultpass_path
        self._tools: dict[str, Any] = {}
        self._client: Any = None

    async def start(self) -> None:
        from langchain_mcp_adapters.client import MultiServerMCPClient

        self._client = MultiServerMCPClient({
            "cultpass": {
                "command": sys.executable,
                "args": ["-m", "agentic.tools.mcp_server"],
                "transport": "stdio",
                "cwd": str(PROJECT_ROOT),
                "env": {
                    "UDA_HUB_CORE_DB": str(self.core_path),
                    "UDA_HUB_CULTPASS_DB": str(self.cultpass_path),
                },
            }
        })
        tools = await self._client.get_tools()
        self._tools = {tool.name: tool for tool in tools}
        required = {"search_knowledge", "lookup_customer_context", "manage_subscription"}
        missing = required - self._tools.keys()
        if missing:
            raise RuntimeError(f"MCP server did not expose expected tools: {sorted(missing)}")

    async def _invoke(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name not in self._tools:
            raise RuntimeError("MCP gateway has not been started")
        result = await self._tools[name].ainvoke(arguments)
        if isinstance(result, dict) and "ok" in result:
            return result
        content = getattr(result, "content", result)
        if isinstance(content, str):
            try:
                decoded = json.loads(content)
                return decoded if isinstance(decoded, dict) else {"ok": True, "result": decoded}
            except json.JSONDecodeError:
                return {"ok": True, "result": content}
        if isinstance(content, list):
            for item in content:
                text = item.get("text") if isinstance(item, dict) else None
                if text:
                    try:
                        decoded = json.loads(text)
                        return decoded if isinstance(decoded, dict) else {"ok": True, "result": decoded}
                    except json.JSONDecodeError:
                        continue
        return {"ok": True, "result": content}

    async def search_knowledge(self, query: str, query_embedding: list[float] | None, limit: int = 3) -> dict[str, Any]:
        return await self._invoke("search_knowledge", {"query": query, "query_embedding": query_embedding, "limit": limit})

    async def lookup_customer_context(self, external_user_id: str) -> dict[str, Any]:
        return await self._invoke("lookup_customer_context", {"external_user_id": external_user_id})

    async def manage_subscription(self, external_user_id: str, action: str) -> dict[str, Any]:
        return await self._invoke("manage_subscription", {"external_user_id": external_user_id, "action": action})
