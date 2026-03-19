from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .supervisor_agent import (
        LivingSupervisorAgent,
        SupervisorConfig,
        build_langgraph_supervisor_workflow,
    )


def __getattr__(name: str):
    if name in {
        "LivingSupervisorAgent",
        "SupervisorConfig",
        "build_langgraph_supervisor_workflow",
    }:
        from .supervisor_agent import (
            LivingSupervisorAgent,
            SupervisorConfig,
            build_langgraph_supervisor_workflow,
        )

        mapping = {
            "LivingSupervisorAgent": LivingSupervisorAgent,
            "SupervisorConfig": SupervisorConfig,
            "build_langgraph_supervisor_workflow": build_langgraph_supervisor_workflow,
        }
        return mapping[name]

    raise AttributeError(f"module 'Supervisor' has no attribute '{name}'")


__all__ = [
    "LivingSupervisorAgent",
    "SupervisorConfig",
    "build_langgraph_supervisor_workflow",
]
