import json
import os
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from langchain.tools import tool
from redis import Redis


class MemoryQueue:
    """Async queue for memory write jobs so workers do not block task execution."""

    MEMORY_WRITES_KEY = "memory_writes"
    DEAD_LETTER_KEY = "memory_writes:dead"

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
    def enqueue_memory_write(
        self,
        collection: str,
        text: str,
        metadata: dict[str, Any] | None = None,
        write_id: str | None = None,
    ) -> dict[str, Any]:
        """Queue a memory write request for async processing."""
        item = {
            "id": write_id or str(uuid4()),
            "collection": collection,
            "text": text,
            "metadata": metadata or {},
            "created_at": self._now_iso(),
        }
        self.redis.lpush(self.MEMORY_WRITES_KEY, json.dumps(item, ensure_ascii=True))
        return {"status": "queued", "queue": self.MEMORY_WRITES_KEY, "item": item}

    @tool
    def dequeue_memory_write(self, block_timeout: int = 1) -> dict[str, Any] | None:
        """Consume the next memory write job."""
        result = self.redis.brpop(self.MEMORY_WRITES_KEY, timeout=max(0, block_timeout))
        if not result:
            return None

        _, raw = result
        return json.loads(raw)

    @tool
    def requeue_failed_write(
        self,
        failed_item: dict[str, Any],
        error: str,
        max_attempts: int = 3,
    ) -> dict[str, Any]:
        """Retry a failed write or move it to dead letter after max attempts."""
        item = dict(failed_item)
        attempts = int(item.get("attempts", 0)) + 1
        item["attempts"] = attempts
        item["last_error"] = error
        item["updated_at"] = self._now_iso()

        if attempts >= max(1, max_attempts):
            self.redis.lpush(self.DEAD_LETTER_KEY, json.dumps(item, ensure_ascii=True))
            return {
                "status": "dead_letter",
                "queue": self.DEAD_LETTER_KEY,
                "item": item,
            }

        self.redis.lpush(self.MEMORY_WRITES_KEY, json.dumps(item, ensure_ascii=True))
        return {"status": "requeued", "queue": self.MEMORY_WRITES_KEY, "item": item}

    @tool
    def memory_queue_stats(self) -> dict[str, int]:
        """Get pending and dead-letter counts."""
        return {
            "pending": self.redis.llen(self.MEMORY_WRITES_KEY),
            "dead_letter": self.redis.llen(self.DEAD_LETTER_KEY),
        }
