import json

import pytest

from datetime import datetime, timedelta
from typing import cast
from uuid import UUID

from pydantic import ValidationError

from errors import ErrorCode

from schemas import (
    GuardedState,
    PlanExecuteState
)

from responses import (
    success_response,
    error_response
)

from logger import (
    get_timestamp,
    create_tool_log,
    summarize_tool_history,
    build_trajectory,
    save_trajectory,
    export_trajectory
)


@pytest.fixture
def success_log():
    return create_tool_log(
        step=1,
        tool_name="weather_lookup",
        args={
            "city": "Barcelona",
            "date": "2027-06-15"
        },
        result=success_response({
            "temperature_c": 26
        }),
        duration_ms=1.25
    )


@pytest.fixture
def error_log():
    return create_tool_log(
        step=2,
        tool_name="weather_lookup",
        args={
            "city": "Unknown City"
        },
        result=error_response(
            ErrorCode.CITY_NOT_FOUND,
            "Місто не знайдено"
        ),
        duration_ms=0.85
    )


@pytest.fixture
def react_state(
    success_log,
    error_log
) -> GuardedState:
    return cast(GuardedState, {
        "messages": [],
        "step_count": 3,
        "max_steps": 10,
        "elapsed_seconds": 2.5,
        "timeout_seconds": 120,
        "last_tool_signature": None,
        "repeated_call_count": 0,
        "tool_history": [
            success_log,
            error_log
        ],
        "rag_call_count": 0,
        "max_rag_calls": 2,
        "pending_tool_call": None,
        "approval_decision": None,
        "booking_completed": False,
        "completed": True,
        "stop_reason": None,
        "final_answer": "Подорож сплановано."
    })


@pytest.fixture
def plan_state(success_log) -> PlanExecuteState:
    return cast(PlanExecuteState, {
        "messages": [],
        "goal": "Спланувати подорож до Барселони",
        "plan": [
            "Перевірити погоду",
            "Знайти визначні місця"
        ],
        "current_step": 2,
        "results": [
            {
                "step_index": 0,
                "step": "Перевірити погоду",
                "status": "success",
                "answer": "Температура 26°C",
                "tool_history": [success_log],
                "react_steps": 2,
                "elapsed_seconds": 1.5,
                "stop_reason": None
            }
        ],
        "react_state": None,
        "tool_history": [success_log],
        "iteration_count": 2,
        "max_iterations": 15,
        "replan_count": 0,
        "max_replans": 3,
        "total_react_steps": 4,
        "elapsed_seconds": 5.5,
        "pending_tool_call": None,
        "approval_decision": None,
        "booking_completed": False,
        "completed": True,
        "stop_reason": None,
        "final_answer": "Маршрут підготовлено."
    })

# ==================================================
# TIMESTAMP
# ==================================================


def test_timestamp_is_valid_iso():
    timestamp = get_timestamp()

    parsed = datetime.fromisoformat(timestamp)

    assert isinstance(parsed, datetime)


def test_timestamp_uses_utc():
    parsed = datetime.fromisoformat(
        get_timestamp()
    )

    assert parsed.utcoffset() == timedelta(0)

# ==================================================
# TOOL EXECUTION LOG
# ==================================================


def test_success_log(success_log):
    assert success_log["step"] == 1
    assert success_log["tool_name"] == "weather_lookup"
    assert success_log["status"] == "success"
    assert success_log["error_code"] is None
    assert success_log["duration_ms"] == 1.25
    assert success_log["args"]["city"] == "Barcelona"


def test_error_log(error_log):
    assert error_log["step"] == 2
    assert error_log["status"] == "error"

    assert (
        error_log["error_code"]
        == "CITY_NOT_FOUND"
    )


def test_log_preserves_result(success_log):
    result = json.loads(
        success_log["result"]
    )

    assert result["status"] == "success"
    assert result["data"]["temperature_c"] == 26


def test_log_contains_timestamp(success_log):
    timestamp = datetime.fromisoformat(
        success_log["timestamp"]
    )

    assert timestamp.utcoffset() == timedelta(0)


def test_duration_rounding():
    entry = create_tool_log(
        step=1,
        tool_name="weather_lookup",
        args={},
        result=success_response({}),
        duration_ms=1.256
    )

    assert entry["duration_ms"] == 1.26


@pytest.mark.parametrize(
    "result",
    [
        "invalid json",
        "{}",
        '{"status": "unknown"}',
        '{"status": "success"}',
        '{"status": "error"}'
    ]
)
def test_invalid_tool_response(result):

    with pytest.raises(ValidationError):
        create_tool_log(
            step=1,
            tool_name="weather_lookup",
            args={},
            result=result,
            duration_ms=1.0
        )

# ==================================================
# METRICS
# ==================================================


def test_empty_history():
    metrics = summarize_tool_history([])

    assert metrics == {
        "total_tool_calls": 0,
        "successful_tool_calls": 0,
        "failed_tool_calls": 0,
        "total_tool_duration_ms": 0,
        "tool_usage": {},
        "error_counts": {}
    }


def test_successful_calls(success_log):
    metrics = summarize_tool_history([
        success_log,
        success_log
    ])

    assert metrics["total_tool_calls"] == 2
    assert metrics["successful_tool_calls"] == 2
    assert metrics["failed_tool_calls"] == 0


def test_failed_calls(error_log):
    metrics = summarize_tool_history([
        error_log,
        error_log
    ])

    assert metrics["successful_tool_calls"] == 0
    assert metrics["failed_tool_calls"] == 2


def test_mixed_history(success_log, error_log):
    metrics = summarize_tool_history([
        success_log,
        error_log
    ])

    assert metrics["total_tool_calls"] == 2
    assert metrics["successful_tool_calls"] == 1
    assert metrics["failed_tool_calls"] == 1


def test_total_duration(success_log, error_log):
    metrics = summarize_tool_history([
        success_log,
        error_log
    ])

    assert metrics["total_tool_duration_ms"] == 2.1


def test_tool_usage(success_log, error_log):
    attraction_log = create_tool_log(
        step=3,
        tool_name="attraction_search",
        args={"city": "Barcelona"},
        result=success_response({}),
        duration_ms=2.0
    )

    metrics = summarize_tool_history([
        success_log,
        error_log,
        attraction_log
    ])

    assert metrics["tool_usage"] == {
        "weather_lookup": 2,
        "attraction_search": 1
    }


def test_error_counts(error_log):
    another_error = create_tool_log(
        step=3,
        tool_name="weather_lookup",
        args={},
        result=error_response(
            ErrorCode.WEATHER_NOT_FOUND,
            "Прогноз відсутній"
        ),
        duration_ms=0.5
    )

    metrics = summarize_tool_history([
        error_log,
        error_log,
        another_error
    ])

    assert metrics["error_counts"] == {
        "CITY_NOT_FOUND": 2,
        "WEATHER_NOT_FOUND": 1
    }

# ==================================================
# REACT TRAJECTORY
# ==================================================


def test_react_trajectory(react_state):
    trajectory = build_trajectory(
        agent_type="react",
        state=react_state,
        thread_id="react-001"
    )

    assert trajectory["agent_type"] == "react"
    assert trajectory["thread_id"] == "react-001"
    assert trajectory["completed"] is True
    assert trajectory["llm_steps"] == 3
    assert trajectory["rag_calls"] == 0
    assert trajectory["elapsed_seconds"] == 2.5

    assert (
        trajectory["final_answer"]
        == "Подорож сплановано."
    )


def test_trajectory_run_id(react_state):
    trajectory = build_trajectory(
        "react",
        react_state
    )

    UUID(trajectory["run_id"])


def test_trajectory_unique_run_ids(react_state):
    first = build_trajectory(
        "react",
        react_state
    )

    second = build_trajectory(
        "react",
        react_state
    )

    assert first["run_id"] != second["run_id"]


def test_trajectory_without_thread_id(react_state):
    trajectory = build_trajectory(
        "react",
        react_state
    )

    assert trajectory["thread_id"] is None


def test_trajectory_serializes_tool_result(react_state):
    trajectory = build_trajectory(
        "react",
        react_state
    )

    result = trajectory["tool_history"][0]["result"]

    assert isinstance(result, dict)
    assert result["status"] == "success"
    assert result["data"]["temperature_c"] == 26


def test_trajectory_does_not_mutate_state(react_state):
    build_trajectory(
        "react",
        react_state
    )

    assert isinstance(
        react_state["tool_history"][0]["result"],
        str
    )


def test_trajectory_metrics(react_state):
    trajectory = build_trajectory(
        "react",
        react_state
    )

    metrics = trajectory["metrics"]

    assert metrics["total_tool_calls"] == 2
    assert metrics["successful_tool_calls"] == 1
    assert metrics["failed_tool_calls"] == 1


def test_stopped_agent_trajectory(react_state):
    react_state["completed"] = False

    react_state["stop_reason"] = (
        ErrorCode.MAX_STEPS_EXCEEDED.value
    )

    react_state["final_answer"] = None

    trajectory = build_trajectory(
        "react",
        react_state
    )

    assert trajectory["completed"] is False

    assert (
        trajectory["stop_reason"]
        == "MAX_STEPS_EXCEEDED"
    )

    assert trajectory["final_answer"] is None


def test_pending_booking_trajectory(react_state):
    react_state["completed"] = False
    react_state["final_answer"] = None

    react_state["pending_tool_call"] = {
        "id": "call-001",
        "name": "booking_confirm",
        "args": {
            "hotel": "Barcelona Central Hotel",
            "dates": {
                "check_in": "2027-06-15",
                "check_out": "2027-06-18"
            },
            "total_cost": 12000
        }
    }

    trajectory = build_trajectory(
        "react",
        react_state
    )

    assert trajectory["completed"] is False

    assert (
        trajectory["pending_tool_call"]["name"]
        == "booking_confirm"
    )

    assert trajectory["booking_completed"] is False


def test_trajectory_elapsed_rounding(react_state):
    react_state["elapsed_seconds"] = 2.123456

    trajectory = build_trajectory(
        "react",
        react_state
    )

    assert trajectory["elapsed_seconds"] == 2.123

# ==================================================
# PLAN-AND-EXECUTE TRAJECTORY
# ==================================================


def test_plan_execute_trajectory(plan_state):
    trajectory = build_trajectory(
        agent_type="plan_execute",
        state=plan_state,
        thread_id="plan-001"
    )

    assert trajectory["agent_type"] == "plan_execute"
    assert trajectory["thread_id"] == "plan-001"
    assert trajectory["completed"] is True
    assert trajectory["plan_iterations"] == 2
    assert trajectory["replan_count"] == 0
    assert trajectory["total_react_steps"] == 4


def test_plan_execute_goal_and_plan(plan_state):
    trajectory = build_trajectory(
        "plan_execute",
        plan_state
    )

    assert trajectory["goal"] == plan_state["goal"]
    assert trajectory["plan"] == plan_state["plan"]


def test_plan_execute_step_results(plan_state):
    trajectory = build_trajectory(
        "plan_execute",
        plan_state
    )

    assert len(trajectory["step_results"]) == 1

    result = trajectory["step_results"][0]

    assert result["step_index"] == 0
    assert result["status"] == "success"
    assert result["react_steps"] == 2


def test_plan_execute_replan_count(plan_state):
    plan_state["replan_count"] = 2

    trajectory = build_trajectory(
        "plan_execute",
        plan_state
    )

    assert trajectory["replan_count"] == 2


def test_plan_execute_metrics(plan_state):
    trajectory = build_trajectory(
        "plan_execute",
        plan_state
    )

    assert (
        trajectory["metrics"]["total_tool_calls"]
        == 1
    )


def test_agent_specific_fields(
    react_state,
    plan_state
):
    react = build_trajectory(
        "react",
        react_state
    )

    plan = build_trajectory(
        "plan_execute",
        plan_state
    )

    assert "llm_steps" in react
    assert "llm_steps" not in plan

    assert "plan" in plan
    assert "plan" not in react


# ==================================================
# JSON FILE EXPORT
# ==================================================


def test_save_trajectory(tmp_path):
    path = tmp_path / "trajectory.json"

    trajectory = {
        "agent_type": "react",
        "completed": True
    }

    saved_path = save_trajectory(
        trajectory,
        path
    )

    assert saved_path == path
    assert path.exists()

    saved_data = json.loads(
        path.read_text(encoding="utf-8")
    )

    assert saved_data == trajectory


def test_save_creates_parent_directories(tmp_path):
    path = (
        tmp_path
        / "results"
        / "react"
        / "trajectory.json"
    )

    save_trajectory(
        {"completed": True},
        path
    )

    assert path.exists()


def test_save_preserves_unicode(tmp_path):
    path = tmp_path / "trajectory.json"

    save_trajectory(
        {
            "answer": "Подорож до Барселони"
        },
        path
    )

    content = path.read_text(
        encoding="utf-8"
    )

    assert "Подорож до Барселони" in content


def test_save_overwrites_existing_file(tmp_path):
    path = tmp_path / "trajectory.json"

    save_trajectory(
        {"version": 1},
        path
    )

    save_trajectory(
        {"version": 2},
        path
    )

    content = json.loads(
        path.read_text(encoding="utf-8")
    )

    assert content == {"version": 2}


def test_save_removes_temporary_file(tmp_path):
    path = tmp_path / "trajectory.json"

    save_trajectory(
        {"completed": True},
        path
    )

    assert list(tmp_path.iterdir()) == [path]


def test_failed_save_preserves_existing_file(tmp_path):
    path = tmp_path / "trajectory.json"

    original = {"version": 1}

    save_trajectory(
        original,
        path
    )

    with pytest.raises(TypeError):
        save_trajectory(
            {
                "invalid": object()
            },
            path
        )

    content = json.loads(
        path.read_text(encoding="utf-8")
    )

    assert content == original


def test_failed_save_removes_temporary_file(tmp_path):
    path = tmp_path / "trajectory.json"

    with pytest.raises(TypeError):
        save_trajectory(
            {
                "invalid": object()
            },
            path
        )

    assert not path.exists()
    assert list(tmp_path.iterdir()) == []


def test_export_react_trajectory(
    tmp_path,
    react_state
):
    path = tmp_path / "react.json"

    result = export_trajectory(
        agent_type="react",
        state=react_state,
        thread_id="react-test",
        file_path=path
    )

    assert result == path

    content = json.loads(
        path.read_text(encoding="utf-8")
    )

    assert content["agent_type"] == "react"
    assert content["thread_id"] == "react-test"
    assert content["llm_steps"] == 3


def test_export_plan_execute_trajectory(
    tmp_path,
    plan_state
):
    path = tmp_path / "plan_execute.json"

    export_trajectory(
        agent_type="plan_execute",
        state=plan_state,
        thread_id="plan-test",
        file_path=path
    )

    content = json.loads(
        path.read_text(encoding="utf-8")
    )

    assert content["agent_type"] == "plan_execute"
    assert content["thread_id"] == "plan-test"
    assert content["plan_iterations"] == 2