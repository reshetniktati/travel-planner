import json

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import TypeAdapter

from config import TRAJECTORY_PATH

from schemas import (
    ToolExecutionLog,
    ToolResponse,
    ToolFailure,
    GuardedState,
    PlanExecuteState
)


def get_timestamp() -> str:
    """Повертає поточний час у форматі ISO 8601 UTC."""

    return datetime.now(
        timezone.utc
    ).isoformat()


def create_tool_log(
    step: int,
    tool_name: str,
    args: dict[str, Any],
    result: str,
    duration_ms: float
) -> ToolExecutionLog:
    """Створює структурований запис виклику інструмента."""

    response = TypeAdapter(
        ToolResponse
    ).validate_json(result)

    error_code = None

    if isinstance(response, ToolFailure):
        error_code = response.error.code.value

    return {
        "step": step,
        "tool_name": tool_name,
        "args": args,
        "status": response.status,
        "error_code": error_code,
        "result": result,
        "duration_ms": round(duration_ms, 2),
        "timestamp": get_timestamp()
    }

def summarize_tool_history(
    history: list[ToolExecutionLog]
) -> dict[str, Any]:
    """Розраховує статистику викликів інструментів."""

    successful_calls = sum(
        1
        for entry in history
        if entry["status"] == "success"
    )

    failed_calls = sum(
        1
        for entry in history
        if entry["status"] == "error"
    )

    tool_usage: dict[str, int] = {}

    error_counts: dict[str, int] = {}

    for entry in history:
        tool_name = entry["tool_name"]

        tool_usage[tool_name] = (
            tool_usage.get(tool_name, 0) + 1
        )

        error_code = entry["error_code"]

        if error_code is not None:
            error_counts[error_code] = (
                error_counts.get(error_code, 0) + 1
            )

    return {
        "total_tool_calls": len(history),
        "successful_tool_calls": successful_calls,
        "failed_tool_calls": failed_calls,
        "total_tool_duration_ms": round(
            sum(
                entry["duration_ms"]
                for entry in history
            ),
            2
        ),
        "tool_usage": tool_usage,
        "error_counts": error_counts
    }


def build_trajectory(
    agent_type: Literal[
        "react",
        "plan_execute"
    ],
    state: GuardedState | PlanExecuteState,
    thread_id: str | None = None
) -> dict[str, Any]:
    """Формує JSON-траєкторію виконання агента."""

    history = state["tool_history"]

    serialized_history = [
        {
            **entry,
            "result": json.loads(
                entry["result"]
            )
        }
        for entry in history
    ]

    trajectory = {
        "run_id": str(uuid4()),
        "thread_id": thread_id,
        "agent_type": agent_type,
        "exported_at": get_timestamp(),
        "completed": state["completed"],
        "stop_reason": state["stop_reason"],
        "elapsed_seconds": round(
            state["elapsed_seconds"],
            3
        ),
        "final_answer": state["final_answer"],
        "booking_completed": state[
            "booking_completed"
        ],
        "pending_tool_call": state[
            "pending_tool_call"
        ],
        "metrics": summarize_tool_history(
            history
        ),
        "tool_history": serialized_history,
        "approval_decision": state.get("approval_decision")
    }

    if agent_type == "react":
        trajectory["llm_steps"] = state[
            "step_count"
        ]

        trajectory["rag_calls"] = state[
            "rag_call_count"
        ]

    else:
        trajectory["goal"] = state["goal"]
        trajectory["plan"] = state["plan"]

        trajectory["plan_iterations"] = state[
            "iteration_count"
        ]

        trajectory["replan_count"] = state[
            "replan_count"
        ]

        trajectory["total_react_steps"] = state[
            "total_react_steps"
        ]

        trajectory["step_results"] = state[
            "results"
        ]

        # Зберігаємо історію рішень Replanner
        trajectory["replan_history"] = state.get(
            "replan_history",
            []
        )

    return trajectory


def save_trajectory(
    trajectory: dict[str, Any],
    file_path: Path = TRAJECTORY_PATH
) -> Path:
    """Зберігає траєкторію у JSON-файл."""

    file_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = file_path.with_name(
        f".{file_path.name}.{uuid4().hex}.tmp"
    )

    try:
        with temporary_path.open(
            mode="w",
            encoding="utf-8"
        ) as file:
            json.dump(
                trajectory,
                file,
                ensure_ascii=False,
                indent=2
            )

        temporary_path.replace(file_path)

    finally:
        temporary_path.unlink(
            missing_ok=True
        )

    return file_path


def export_trajectory(
    agent_type: Literal[
        "react",
        "plan_execute"
    ],
    state: GuardedState | PlanExecuteState,
    thread_id: str | None = None,
    file_path: Path = TRAJECTORY_PATH
) -> Path:
    """Формує та зберігає траєкторію агента."""

    trajectory = build_trajectory(
        agent_type=agent_type,
        state=state,
        thread_id=thread_id
    )

    return save_trajectory(
        trajectory,
        file_path
    )