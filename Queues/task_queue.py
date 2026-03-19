import json
import os
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from langchain.tools import tool
from redis import Redis


class TaskQueue:
    """Priority task queue for supervisor-driven work intake."""

    PRIORITY_KEYS = {
        "high": "tasks:high",
        "medium": "tasks:medium",
        "low": "tasks:low",
    }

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

    def _validate_priority(self, priority: str) -> str:
        normalized = (priority or "medium").lower().strip()
        if normalized not in self.PRIORITY_KEYS:
            raise ValueError("priority must be one of: high, medium, low")
        return normalized

    @tool
    def enqueue_task(
        self,
        task_type: str,
        goal: str,
        priority: str = "medium",
        url: str | None = None,
        context: str | None = None,
        payload: dict[str, Any] | None = None,
        task_id: str | None = None,
    ) -> dict[str, Any]:
        """Push a task to one of three priority queues."""
        prio = self._validate_priority(priority)
        queue_key = self.PRIORITY_KEYS[prio]
        item = {
            "id": task_id or str(uuid4()),
            "type": task_type,
            "goal": goal,
            "url": url,
            "context": context,
            "payload": payload or {},
            "priority": prio,
            "created_at": self._now_iso(),
        }
        self.redis.lpush(queue_key, json.dumps(item, ensure_ascii=True))
        return {"status": "queued", "queue": queue_key, "task": item}

    @tool
    def dequeue_next_task(self, block_timeout: int = 1) -> dict[str, Any] | None:
        """Pop the next task in priority order (high -> medium -> low)."""
        keys = [
            self.PRIORITY_KEYS["high"],
            self.PRIORITY_KEYS["medium"],
            self.PRIORITY_KEYS["low"],
        ]
        result = self.redis.brpop(keys, timeout=max(0, block_timeout))
        if not result:
            return None

        key, raw = result
        task = json.loads(raw)
        return {"queue": key, "task": task}

    @tool
    def queue_depth(self) -> dict[str, int]:
        """Get pending count for all priority queues."""
        return {
            "high": self.redis.llen(self.PRIORITY_KEYS["high"]),
            "medium": self.redis.llen(self.PRIORITY_KEYS["medium"]),
            "low": self.redis.llen(self.PRIORITY_KEYS["low"]),
        }

    @tool
    def purge_priority_queue(self, priority: str, confirm: str = "") -> bool:
        """Delete all tasks in a priority queue. Requires confirm=YES_DELETE."""
        if confirm != "YES_DELETE":
            return False

        prio = self._validate_priority(priority)
        self.redis.delete(self.PRIORITY_KEYS[prio])
        return True
