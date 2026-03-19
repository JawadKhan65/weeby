import json
import os
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from langchain.tools import tool
from redis import Redis


class InterruptQueue:
    """Queue for blocked-task interrupts raised by worker agents."""

    INTERRUPTS_KEY = "interrupts"
    RESOLVED_KEY = "interrupts:resolved"

    def __init__(
        self,
        host: str | None = None,
        port: int | None = None,
        db: int | None = None,
        password: str | None = None,
    ):
        self.redis = Redis(
            host=host or os.getenv("REDIS_HOST", "localhost"),
            port=port or int(os.getenv("REDIS_PORT", 6379)),
            db=db or int(os.getenv("REDIS_DB", 0)),
            password=password or os.getenv("REDIS_PASSWORD"),
            decode_responses=True,
        )

    def _now_iso(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    @tool
    def push_interrupt(
        self,
        task_id: str,
        reason: str,
        url: str | None = None,
        screenshot_path: str | None = None,
        details: dict[str, Any] | None = None,
        severity: str = "medium",
        interrupt_id: str | None = None,
    ) -> dict[str, Any]:
        """Push an interrupt event when an agent is blocked."""
        item = {
            "interrupt_id": interrupt_id or str(uuid4()),
            "task_id": task_id,
            "reason": reason,
            "url": url,
            "screenshot_path": screenshot_path,
            "details": details or {},
            "severity": severity,
            "timestamp": self._now_iso(),
        }
        self.redis.lpush(self.INTERRUPTS_KEY, json.dumps(item, ensure_ascii=True))
        return {"status": "queued", "queue": self.INTERRUPTS_KEY, "interrupt": item}

    @tool
    def pop_interrupt(self, block_timeout: int = 1) -> dict[str, Any] | None:
        """Consume next interrupt event for supervisor handling."""
        result = self.redis.brpop(self.INTERRUPTS_KEY, timeout=max(0, block_timeout))
        if not result:
            return None

        _, raw = result
        return json.loads(raw)

    @tool
    def resolve_interrupt(
        self,
        interrupt: dict[str, Any],
        resolution: str,
        resolved_by: str,
    ) -> dict[str, Any]:
        """Store a resolved interrupt record for auditing."""
        item = dict(interrupt)
        item["resolution"] = resolution
        item["resolved_by"] = resolved_by
        item["resolved_at"] = self._now_iso()
        self.redis.lpush(self.RESOLVED_KEY, json.dumps(item, ensure_ascii=True))
        return {"status": "resolved", "queue": self.RESOLVED_KEY, "interrupt": item}

    @tool
    def interrupt_stats(self) -> dict[str, int]:
        """Get pending and resolved interrupt counts."""
        return {
            "pending": self.redis.llen(self.INTERRUPTS_KEY),
            "resolved": self.redis.llen(self.RESOLVED_KEY),
        }
