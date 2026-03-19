import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from dotenv import load_dotenv
from langchain.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent
from langgraph_supervisor import create_supervisor

from Queues.interrupt_queue import InterruptQueue
from Queues.memory_queue import MemoryQueue
from Queues.message_queue import MessageQueue
from Queues.task_queue import TaskQueue


@dataclass
class SupervisorConfig:
    idle_sleep_seconds: float = 4.0
    active_sleep_seconds: float = 1.5
    message_reply_timeout: int = 20
    memory_retry_limit: int = 3
    max_cycles: int | None = None


class LivingSupervisorAgent:
    """Autonomous supervisor that continuously coordinates queue-driven work."""

    def __init__(self, config: SupervisorConfig | None = None):
        self.config = config or SupervisorConfig()
        self.task_queue = TaskQueue()
        self.memory_queue = MemoryQueue()
        self.message_queue = MessageQueue()
        self.interrupt_queue = InterruptQueue()
        self.supervisor_inbox = "supervisor"
        self._memory_agent = None
        self._user_agent = None
        self._goal_progress: dict[str, int] = {}
        self._goal_targets: dict[str, int] = {}

    def _get_memory_agent(self):
        if self._memory_agent is None:
            from Agents.memory_manager_agent import memory_manager_agent

            self._memory_agent = memory_manager_agent
        return self._memory_agent

    def _get_user_agent(self):
        if self._user_agent is None:
            from Agents.user_agent import user_agent

            self._user_agent = user_agent
        return self._user_agent

    def _now_iso(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    def _invoke_tool(self, tool_obj: Any, payload: dict[str, Any] | None = None) -> Any:
        tool_input = payload or {}
        try:
            return tool_obj.invoke(tool_input)
        except Exception as exc:
            # Fallback for class-based @tool methods whose schema still includes `self`.
            if "self" not in str(exc):
                raise

            func = getattr(tool_obj, "func", None)
            qualname = getattr(func, "__qualname__", "") if func else ""

            if qualname.startswith("TaskQueue."):
                instance = self.task_queue
            elif qualname.startswith("MemoryQueue."):
                instance = self.memory_queue
            elif qualname.startswith("MessageQueue."):
                instance = self.message_queue
            elif qualname.startswith("InterruptQueue."):
                instance = self.interrupt_queue
            else:
                raise

            if not callable(func):
                raise

            return func(instance, **tool_input)

    def _log(self, message: str) -> None:
        print(f"[supervisor] {message}")

    def _enqueue_memory_event(
        self, text: str, metadata: dict[str, Any] | None = None
    ) -> None:
        self._invoke_tool(
            self.memory_queue.enqueue_memory_write,
            {
                "collection": "tasks",
                "text": text,
                "metadata": metadata or {},
            },
        )

    def _handle_interrupt_once(self) -> bool:
        interrupt = self._invoke_tool(
            self.interrupt_queue.pop_interrupt,
            {"block_timeout": 0},
        )
        if not interrupt:
            return False

        reason = str(interrupt.get("reason", "UNKNOWN")).upper()
        task_id = interrupt.get("task_id", "unknown")

        if reason in {"CAPTCHA", "LOGIN_REQUIRED", "RATE_LIMIT"}:
            resolution = "Escalated to user_agent via message queue for human-context/action hints."
            self._invoke_tool(
                self.message_queue.send_message,
                {
                    "to_agent": "user_agent",
                    "from_agent": self.supervisor_inbox,
                    "request": f"Interrupt on task {task_id}: {reason}. Provide guidance.",
                    "reply_to": f"messages:{self.supervisor_inbox}",
                    "payload": interrupt,
                },
            )
        else:
            resolution = "Logged for audit and marked resolved by supervisor policy."

        self._invoke_tool(
            self.interrupt_queue.resolve_interrupt,
            {
                "interrupt": interrupt,
                "resolution": resolution,
                "resolved_by": "supervisor_agent",
            },
        )

        self._enqueue_memory_event(
            text=f"Resolved interrupt for task {task_id}: {reason}.",
            metadata={
                "source": "supervisor",
                "type": "interrupt_resolution",
                "task_id": task_id,
            },
        )
        self._log(f"Interrupt handled for task={task_id}, reason={reason}")
        return True

    def _handle_memory_write_once(self) -> bool:
        item = self._invoke_tool(
            self.memory_queue.dequeue_memory_write,
            {"block_timeout": 0},
        )
        if not item:
            return False

        try:
            prompt = (
                "Store this memory entry exactly and return a short confirmation: "
                + json.dumps(item, ensure_ascii=True)
            )
            self._get_memory_agent().invoke(
                {"messages": [{"role": "user", "content": prompt}]}
            )
            self._log(f"Memory write processed id={item.get('id')}")
        except Exception as exc:
            self._invoke_tool(
                self.memory_queue.requeue_failed_write,
                {
                    "failed_item": item,
                    "error": str(exc),
                    "max_attempts": self.config.memory_retry_limit,
                },
            )
            self._log(f"Memory write failed and requeued id={item.get('id')}: {exc}")

        return True

    def _ask_user_agent(self, task: dict[str, Any]) -> dict[str, Any]:
        goal = task.get("goal", "")
        payload = task.get("payload", {})
        query = payload.get("query") or goal or "Fetch requested user data"

        result = self._get_user_agent().invoke(
            {"messages": [{"role": "user", "content": query}]}
        )
        final_msg = result.get("messages", [])[-1] if result.get("messages") else None
        content = getattr(final_msg, "content", "") if final_msg else ""
        return {"status": "ok", "result": content}

    def _track_target(self, task: dict[str, Any]) -> dict[str, Any] | None:
        payload = (
            task.get("payload", {}) if isinstance(task.get("payload"), dict) else {}
        )
        target_name = payload.get("target_name") or task.get("goal")
        target_count = payload.get("target_count")

        if not target_name or target_count is None:
            return None

        try:
            target_total = max(1, int(target_count))
        except (TypeError, ValueError):
            return None

        current = self._goal_progress.get(target_name, 0) + 1
        self._goal_progress[target_name] = current
        self._goal_targets[target_name] = target_total

        return {
            "target_name": target_name,
            "progress": current,
            "target_total": target_total,
            "reached": current >= target_total,
        }

    def _delegate_web_task(self, task: dict[str, Any]) -> dict[str, Any]:
        request_id = str(task.get("id", "")) or f"task-{int(time.time())}"
        self._invoke_tool(
            self.message_queue.send_message,
            {
                "to_agent": "web_agent",
                "from_agent": self.supervisor_inbox,
                "request": task.get("goal", "Execute web task"),
                "reply_to": f"messages:{self.supervisor_inbox}",
                "payload": task,
                "request_id": request_id,
            },
        )

        reply = self._invoke_tool(
            self.message_queue.wait_for_message,
            {
                "agent_name": self.supervisor_inbox,
                "timeout": self.config.message_reply_timeout,
            },
        )
        if not reply:
            self._invoke_tool(
                self.interrupt_queue.push_interrupt,
                {
                    "task_id": task.get("id", "unknown"),
                    "reason": "WEB_AGENT_TIMEOUT",
                    "url": task.get("url"),
                    "details": {
                        "request_id": request_id,
                        "goal": task.get("goal"),
                    },
                    "severity": "high",
                },
            )
            return {"status": "timeout", "request_id": request_id}

        return {"status": "ok", "reply": reply}

    def _process_task(self, task_wrapper: dict[str, Any]) -> bool:
        task = task_wrapper.get("task", {})
        task_id = task.get("id", "unknown")
        task_type = str(task.get("type", "GENERIC")).upper()
        goal = task.get("goal", "")

        self._log(f"Processing task {task_id} type={task_type}")

        try:
            if task_type in {"MEMORY", "MEMORY_WRITE"}:
                self._invoke_tool(
                    self.memory_queue.enqueue_memory_write,
                    {
                        "collection": task.get("payload", {}).get(
                            "collection", "tasks"
                        ),
                        "text": task.get("payload", {}).get("text", goal),
                        "metadata": {
                            **task.get("payload", {}).get("metadata", {}),
                            "task_id": task_id,
                            "source": "supervisor_task",
                        },
                    },
                )
                outcome = {"status": "queued_memory_write"}
            elif task_type in {"USER", "USER_DATA", "PROFILE"}:
                outcome = self._ask_user_agent(task)
            elif task_type in {"WEB", "BROWSE", "RESEARCH"}:
                outcome = self._delegate_web_task(task)
            else:
                self._invoke_tool(
                    self.interrupt_queue.push_interrupt,
                    {
                        "task_id": task_id,
                        "reason": "UNSUPPORTED_TASK_TYPE",
                        "url": task.get("url"),
                        "details": {"task_type": task_type, "goal": goal},
                        "severity": "medium",
                    },
                )
                outcome = {"status": "unsupported", "task_type": task_type}

            self._enqueue_memory_event(
                text=(
                    f"Task {task_id} ({task_type}) processed with outcome: "
                    f"{json.dumps(outcome, ensure_ascii=True)}"
                ),
                metadata={
                    "task_id": task_id,
                    "task_type": task_type,
                    "source": "supervisor",
                },
            )

            target_state = self._track_target(task)
            if target_state:
                self._log(
                    "Target progress "
                    f"{target_state['target_name']}: "
                    f"{target_state['progress']}/{target_state['target_total']}"
                )
                if target_state["reached"]:
                    self._enqueue_memory_event(
                        text=(
                            "Target reached: "
                            f"{target_state['target_name']} "
                            f"({target_state['progress']}/{target_state['target_total']})."
                        ),
                        metadata={"source": "supervisor", "type": "target_reached"},
                    )

            return True
        except Exception as exc:
            self._invoke_tool(
                self.interrupt_queue.push_interrupt,
                {
                    "task_id": task_id,
                    "reason": "TASK_PROCESSING_ERROR",
                    "url": task.get("url"),
                    "details": {"error": str(exc), "task": task},
                    "severity": "high",
                },
            )
            self._log(f"Task failed task_id={task_id}: {exc}")
            return True

    def run_once(self) -> bool:
        did_work = False

        # Handle urgent unblocks first.
        if self._handle_interrupt_once():
            did_work = True

        # Drain one pending memory write each cycle.
        if self._handle_memory_write_once():
            did_work = True

        task_wrapper = self._invoke_tool(
            self.task_queue.dequeue_next_task,
            {"block_timeout": 0},
        )
        if task_wrapper:
            did_work = self._process_task(task_wrapper) or did_work

        return did_work

    def run_forever(self) -> None:
        self._log("Living supervisor started.")
        self._log("Polling task, memory, message, and interrupt queues continuously.")

        cycles = 0
        while True:
            did_work = self.run_once()
            cycles += 1

            if self.config.max_cycles is not None and cycles >= self.config.max_cycles:
                self._log("Reached max_cycles. Stopping supervisor loop.")
                break

            sleep_seconds = (
                self.config.active_sleep_seconds
                if did_work
                else self.config.idle_sleep_seconds
            )
            time.sleep(max(0.2, sleep_seconds))


def build_langgraph_supervisor_workflow(
    supervisor: LivingSupervisorAgent,
):
    """Optional LangGraph supervisor wrapper around the living queue supervisor."""

    @tool
    def process_one_cycle() -> str:
        """Run one supervisor cycle (interrupts, memory writes, and one task)."""
        did_work = supervisor.run_once()
        return "processed" if did_work else "idle"

    @tool
    def inspect_task_depth() -> dict[str, int]:
        """Inspect high/medium/low task queue backlog."""
        return supervisor._invoke_tool(supervisor.task_queue.queue_depth, {})

    @tool
    def inspect_interrupts() -> dict[str, int]:
        """Inspect pending/resolved interrupt queue counts."""
        return supervisor._invoke_tool(supervisor.interrupt_queue.interrupt_stats, {})

    model = ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL", "gemini-2.0-flash"),
        api_key=os.getenv("GEMINI_API_KEY"),
        temperature=0.2,
    )

    queue_ops_agent = create_react_agent(
        model=model,
        tools=[process_one_cycle, inspect_task_depth, inspect_interrupts],
        name="queue_ops_agent",
        prompt=(
            "You operate one cycle at a time. Prefer process_one_cycle first, "
            "then inspect depths when needed."
        ),
    )

    workflow = create_supervisor(
        [queue_ops_agent],
        model=model,
        prompt=(
            "You are the top-level supervisor for a living autonomous system. "
            "Keep the system healthy, process work continuously, and avoid resource spikes."
        ),
        output_mode="last_message",
    )
    return workflow


if __name__ == "__main__":
    load_dotenv()
    config = SupervisorConfig(
        idle_sleep_seconds=float(os.getenv("SUPERVISOR_IDLE_SLEEP", "4")),
        active_sleep_seconds=float(os.getenv("SUPERVISOR_ACTIVE_SLEEP", "1.5")),
        message_reply_timeout=int(os.getenv("SUPERVISOR_REPLY_TIMEOUT", "20")),
        memory_retry_limit=int(os.getenv("SUPERVISOR_MEMORY_RETRY", "3")),
        max_cycles=(
            int(os.getenv("SUPERVISOR_MAX_CYCLES"))
            if os.getenv("SUPERVISOR_MAX_CYCLES")
            else None
        ),
    )
    LivingSupervisorAgent(config=config).run_forever()
