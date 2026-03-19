import json
import os
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from langchain.tools import tool
from redis import Redis


class MessageQueue:
    """Agent-to-agent mailbox queues using messages:<agent_name> channels."""

    CHANNEL_PREFIX = "messages"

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

    def _channel(self, agent_name: str) -> str:
        name = (agent_name or "").strip()
        if not name:
            raise ValueError("agent_name cannot be empty")
        return f"{self.CHANNEL_PREFIX}:{name}"

    @tool
    def send_message(
        self,
        to_agent: str,
        from_agent: str,
        request: str,
        reply_to: str | None = None,
        payload: dict[str, Any] | None = None,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        """Send a request message to another agent channel."""
        msg = {
            "request_id": request_id or str(uuid4()),
            "from": from_agent,
            "to": to_agent,
            "request": request,
            "reply_to": reply_to or self._channel(from_agent),
            "payload": payload or {},
            "timestamp": self._now_iso(),
        }
        channel = self._channel(to_agent)
        self.redis.lpush(channel, json.dumps(msg, ensure_ascii=True))
        return {"status": "sent", "channel": channel, "message": msg}

    @tool
    def wait_for_message(
        self, agent_name: str, timeout: int = 10
    ) -> dict[str, Any] | None:
        """Block until a message arrives for an agent, or timeout."""
        channel = self._channel(agent_name)
        result = self.redis.brpop(channel, timeout=max(0, timeout))
        if not result:
            return None

        _, raw = result
        return json.loads(raw)

    @tool
    def reply_message(
        self,
        reply_to: str,
        from_agent: str,
        request_id: str,
        response: str,
        status: str = "ok",
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Send a response back to a reply queue."""
        msg = {
            "request_id": request_id,
            "from": from_agent,
            "status": status,
            "response": response,
            "payload": payload or {},
            "timestamp": self._now_iso(),
        }
        self.redis.lpush(reply_to, json.dumps(msg, ensure_ascii=True))
        return {"status": "sent", "channel": reply_to, "message": msg}

    @tool
    def queue_size(self, agent_name: str) -> int:
        """Return pending message count for an agent inbox."""
        return self.redis.llen(self._channel(agent_name))
