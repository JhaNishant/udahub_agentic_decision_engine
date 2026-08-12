"""Structured, searchable JSON Lines observability for local runs."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class EventLogger:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path

    def emit(self, event: str, thread_id: str, **payload: Any) -> dict[str, Any]:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": event,
            "thread_id": thread_id,
            **self._redact(payload),
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        return record

    @staticmethod
    def _redact(value: Any) -> Any:
        """Keep credentials out of JSON Lines even if an upstream error echoes one."""
        api_key = os.getenv("OPENAI_API_KEY", "")
        if isinstance(value, dict):
            return {key: EventLogger._redact(item) for key, item in value.items()}
        if isinstance(value, list):
            return [EventLogger._redact(item) for item in value]
        if isinstance(value, str):
            redacted = value.replace(api_key, "[REDACTED]") if api_key else value
            return re.sub(r"sk-[A-Za-z0-9_-]+", "[REDACTED]", redacted)
        return value
