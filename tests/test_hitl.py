"""Перевіряємо справжній граф і SQLite, підмінюючи лише LLM."""
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage

import hitl
import plan_execute as pe
import react_agent as ra
from persistence import start_session, resume_session, inspect_session, submit_approval
from schemas import Plan

ARGS = {
    "hotel": "Barcelona Central Hotel",
    "dates": {"check_in": "2027-06-15", "check_out": "2027-06-17"},
    "total_cost": 12000,
}
QUERY = "Симулюй бронювання Barcelona Central Hotel на 15–17 червня 2027 за 12000 UAH."


@pytest.fixture
def booking_model(monkeypatch):
    planner = MagicMock()
    planner.bind.return_value = planner
    planner.invoke.return_value = Plan(goal=QUERY, steps=["Запропонувати booking_confirm"])
    monkeypatch.setattr(pe, "planner_llm", planner)
    model = MagicMock()
    model.bind.return_value = model
    model.bind_tools.return_value = model
    model.invoke.return_value = AIMessage(content="", tool_calls=[
        {"name": "booking_confirm", "args": ARGS, "id": "booking-1", "type": "tool_call"}
    ])
    monkeypatch.setattr(ra, "llm", model)
    actual = hitl.RISKY_TOOL_MAP["booking_confirm"]
    spy = MagicMock(wraps=actual)
    monkeypatch.setitem(hitl.RISKY_TOOL_MAP, "booking_confirm", spy)
    return spy


def test_waits_for_approval_and_survives_reconnection(tmp_path, booking_model):
    db = tmp_path / "test.db"
    result = start_session(QUERY, "approval", db, save_log=False)
    assert result["pending_tool_call"]["args"] == ARGS
    assert result["completed"] is False
    assert not result["booking_completed"]
    booking_model.invoke.assert_not_called()
    snapshot = inspect_session("approval", db)
    assert snapshot["next_nodes"] == ["human_approval"]
    assert snapshot["pending_tool_call"]["args"] == ARGS
    with pytest.raises(ValueError, match="очікує рішення"):
        resume_session("approval", db, save_log=False)
    booking_model.invoke.assert_not_called()
    result = submit_approval("approval", "approve", db, save_log=False)
    assert result["booking_completed"] and result["completed"]
    assert result["pending_tool_call"] is None
    assert result["tool_history"][-1]["status"] == "success"
    booking_model.invoke.assert_called_once_with(ARGS)
    assert not inspect_session("approval", db)["next_nodes"]
    with pytest.raises(ValueError, match="не очікує"):
        submit_approval("approval", "approve", db, save_log=False)
    booking_model.invoke.assert_called_once()


def test_reject(tmp_path, booking_model):
    db = tmp_path / "test.db"
    start_session(QUERY, "reject", db, save_log=False)
    result = submit_approval("reject", "reject", db, save_log=False)
    assert result["stop_reason"] == "BOOKING_REJECTED"
    assert result["booking_completed"] is False
    assert result["completed"] is False
    booking_model.invoke.assert_not_called()
    assert not inspect_session("reject", db)["next_nodes"]


def test_react_cannot_execute_booking(booking_model):
    result = ra.run_react(QUERY, save_log=False)
    assert result["stop_reason"] == "APPROVAL_REQUIRED"
    assert result["pending_tool_call"]["args"] == ARGS
    booking_model.invoke.assert_not_called()


def test_approval_node_without_decision(booking_model):
    state = pe.create_plan_execute_state(QUERY)
    state["pending_tool_call"] = {"id": "1", "name": "booking_confirm", "args": ARGS}
    result = hitl.human_approval_node(state)
    assert result["stop_reason"] == "APPROVAL_REQUIRED"
    booking_model.invoke.assert_not_called()


def test_duplicate_blocked(booking_model):
    state = pe.create_plan_execute_state(QUERY)
    state["pending_tool_call"] = {"id": "1", "name": "booking_confirm", "args": ARGS}
    state["approval_decision"] = "approve"
    state["booking_completed"] = True
    result = hitl.human_approval_node(state)
    assert result["stop_reason"] == "DUPLICATE_BOOKING"
    booking_model.invoke.assert_not_called()


def test_invalid_booking_arguments_never_reach_hitl(booking_model, monkeypatch):
    invalid = {**ARGS, "total_cost": -1}
    model = MagicMock()
    model.bind.return_value = model
    model.bind_tools.return_value = model
    model.invoke.side_effect = [
        AIMessage(content="", tool_calls=[
            {"name": "booking_confirm", "args": invalid, "id": "invalid", "type": "tool_call"}
        ]),
        AIMessage(content="Некоректна ціна бронювання."),
    ]
    monkeypatch.setattr(ra, "llm", model)
    result = ra.run_react(QUERY, save_log=False)
    assert result["pending_tool_call"] is None
    assert result["tool_history"][-1]["error_code"] == "VALIDATION_ERROR"
    booking_model.invoke.assert_not_called()


def test_no_approval_without_session(tmp_path, booking_model):
    with pytest.raises(ValueError, match="не очікує"):
        submit_approval("missing", "approve", tmp_path / "missing.db", save_log=False)
    booking_model.invoke.assert_not_called()
