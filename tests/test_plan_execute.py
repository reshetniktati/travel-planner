
import pytest

from unittest.mock import MagicMock
from langchain_core.messages import AIMessage

import plan_execute as pe

from schemas import Plan, ReplanDecision
from errors import ErrorCode
from react_agent import create_initial_state


# ==================================================
# FIXTURES
# ==================================================


@pytest.fixture
def state():
    """Початковий стан Plan-and-Execute."""

    result = pe.create_plan_execute_state(
        "Сплануй подорож до Барселони"
    )

    result["plan"] = [
        "Перевірити погоду",
        "Знайти пам'ятки",
        "Розрахувати бюджет"
    ]

    return result


@pytest.fixture
def successful_react_state():
    """Результат успішного вкладеного ReAct."""

    result = create_initial_state(
        "Перевірити погоду"
    )

    result.update({
        "completed": True,
        "final_answer": "22°C, дощ",
        "step_count": 2,
        "elapsed_seconds": 1.5
    })

    return result


@pytest.fixture
def state_with_result(
    state,
    successful_react_state
):
    """Стан із результатом першого кроку."""

    state["results"] = [
        pe.create_step_result(
            step_index=0,
            step=state["plan"][0],
            react_state=successful_react_state
        )
    ]

    state["iteration_count"] = 1

    return state


@pytest.fixture
def mock_planner(monkeypatch):
    """Замінює Planner LLM."""

    mock = MagicMock()

    mock.bind.return_value = mock

    monkeypatch.setattr(
        pe,
        "planner_llm",
        mock
    )

    return mock


@pytest.fixture
def mock_replanner(monkeypatch):
    """Замінює Replanner LLM."""

    mock = MagicMock()

    mock.bind.return_value = mock

    monkeypatch.setattr(
        pe,
        "replanner_llm",
        mock
    )

    return mock


@pytest.fixture
def mock_finalizer(monkeypatch):
    """Замінює LLM для фінальної відповіді."""

    mock = MagicMock()

    mock.bind.return_value = mock

    monkeypatch.setattr(
        pe,
        "llm",
        mock
    )

    return mock


@pytest.fixture
def mock_nested_graph(
    monkeypatch,
    successful_react_state
):
    """Замінює вкладений ReAct Graph."""

    graph = MagicMock()

    graph.invoke.return_value = (
        successful_react_state
    )

    monkeypatch.setattr(
        pe,
        "build_react_graph",
        lambda: graph
    )

    return graph


# ==================================================
# INITIAL STATE
# ==================================================


def test_create_initial_state():
    state = pe.create_plan_execute_state(
        "Подорож до Барселони"
    )

    assert state["goal"] == "Подорож до Барселони"
    assert state["plan"] == []
    assert state["results"] == []
    assert state["tool_history"] == []
    assert state["replan_history"] == []
    assert state["current_step"] == 0
    assert state["iteration_count"] == 0
    assert state["replan_count"] == 0
    assert state["total_react_steps"] == 0
    assert state["elapsed_seconds"] == 0
    assert state["completed"] is False
    assert state["stop_reason"] is None
    assert state["final_answer"] is None


def test_stop_plan_execute():
    result = pe.stop_plan_execute(
        ErrorCode.TIMEOUT_EXCEEDED
    )

    assert result["completed"] is False
    assert result["final_answer"] is None
    assert result["stop_reason"] == (
        "TIMEOUT_EXCEEDED"
    )


# ==================================================
# PLANNER
# ==================================================


def test_planner_success(
    state,
    mock_planner
):
    mock_planner.invoke.return_value = Plan(
        goal="Подорож до Барселони",
        steps=[
            "Перевірити погоду",
            "Знайти пам'ятки"
        ]
    )

    result = pe.planner_node(state)

    assert result["goal"] == "Подорож до Барселони"
    assert len(result["plan"]) == 2
    assert result["current_step"] == 0
    assert result["stop_reason"] is None

    mock_planner.invoke.assert_called_once()


def test_planner_timeout(
    state,
    mock_planner
):
    state["elapsed_seconds"] = pe.TIMEOUT_SECONDS

    result = pe.planner_node(state)

    assert result["stop_reason"] == (
        "TIMEOUT_EXCEEDED"
    )

    mock_planner.invoke.assert_not_called()


def test_planner_invalid_response(
    state,
    mock_planner
):
    mock_planner.invoke.return_value = {
        "invalid": True
    }

    result = pe.planner_node(state)

    assert result["stop_reason"] == (
        "INTERNAL_ERROR"
    )


def test_planner_exception(
    state,
    mock_planner
):
    mock_planner.invoke.side_effect = RuntimeError(
        "API error"
    )

    result = pe.planner_node(state)

    assert result["completed"] is False
    assert result["stop_reason"] == (
        "INTERNAL_ERROR"
    )


# ==================================================
# CONTEXT PROPAGATION
# ==================================================


def test_build_step_query(state):
    query = pe.build_step_query(state)

    assert state["goal"] in query
    assert state["plan"][0] in query


def test_previous_results_in_context(
    state_with_result
):
    state_with_result["current_step"] = 1

    query = pe.build_step_query(
        state_with_result
    )

    assert "22°C" in query
    assert "дощ" in query
    assert "Знайти пам'ятки" in query


def test_create_nested_react_state(state):
    result = pe.create_nested_react_state(
        state
    )

    assert result["step_count"] == 0
    assert result["tool_history"] == []
    assert result["completed"] is False


def test_nested_react_shared_timeout(state):
    state["elapsed_seconds"] = 20.5

    result = pe.create_nested_react_state(
        state
    )

    assert result["timeout_seconds"] == (
        pe.TIMEOUT_SECONDS - 20.5
    )


def test_nested_react_booking_state(state):
    state["booking_completed"] = True

    result = pe.create_nested_react_state(
        state
    )

    assert result["booking_completed"] is True


# ==================================================
# STEP RESULT
# ==================================================


def test_successful_step_result(
    successful_react_state
):
    result = pe.create_step_result(
        step_index=0,
        step="Перевірити погоду",
        react_state=successful_react_state
    )

    assert result["step_index"] == 0
    assert result["status"] == "success"
    assert result["answer"] == "22°C, дощ"
    assert result["react_steps"] == 2


def test_failed_step_result(
    successful_react_state
):
    successful_react_state.update({
        "completed": False,
        "final_answer": None,
        "stop_reason": "MAX_STEPS_EXCEEDED"
    })

    result = pe.create_step_result(
        step_index=0,
        step="Перевірити погоду",
        react_state=successful_react_state
    )

    assert result["status"] == "error"
    assert result["stop_reason"] == (
        "MAX_STEPS_EXCEEDED"
    )


# ==================================================
# EXECUTOR
# ==================================================


def test_executor_success(
    state,
    mock_nested_graph
):
    result = pe.executor_node(state)

    assert result["iteration_count"] == 1
    assert result["total_react_steps"] == 2
    assert len(result["results"]) == 1
    assert result["results"][0]["status"] == (
        "success"
    )

    mock_nested_graph.invoke.assert_called_once()


def test_executor_preserves_previous_results(
    state_with_result,
    mock_nested_graph
):
    state_with_result["current_step"] = 1

    result = pe.executor_node(
        state_with_result
    )

    assert len(result["results"]) == 2
    assert result["results"][0]["step_index"] == 0
    assert result["results"][1]["step_index"] == 1
    assert result["iteration_count"] == 2


def test_executor_timeout(
    state,
    mock_nested_graph
):
    state["elapsed_seconds"] = pe.TIMEOUT_SECONDS

    result = pe.executor_node(state)

    assert result["stop_reason"] == (
        "TIMEOUT_EXCEEDED"
    )

    mock_nested_graph.invoke.assert_not_called()


def test_executor_max_iterations(
    state,
    mock_nested_graph
):
    state["iteration_count"] = state[
        "max_iterations"
    ]

    result = pe.executor_node(state)

    assert result["stop_reason"] == (
        "MAX_STEPS_EXCEEDED"
    )

    mock_nested_graph.invoke.assert_not_called()


def test_executor_invalid_step(
    state,
    mock_nested_graph
):
    state["current_step"] = 100

    result = pe.executor_node(state)

    assert result["stop_reason"] == (
        "INTERNAL_ERROR"
    )

    mock_nested_graph.invoke.assert_not_called()


def test_executor_exception(
    state,
    mock_nested_graph
):
    mock_nested_graph.invoke.side_effect = (
        RuntimeError("Nested graph failed")
    )

    result = pe.executor_node(state)

    assert result["completed"] is False
    assert result["stop_reason"] == (
        "INTERNAL_ERROR"
    )


# ==================================================
# REPLAN DECISIONS
# ==================================================


def test_apply_continue(state):
    decision = ReplanDecision(
        action="continue",
        reasoning="Крок виконано"
    )

    result = pe.apply_replan_decision(
        state,
        decision
    )

    assert result["current_step"] == 1


def test_apply_finish(state):
    decision = ReplanDecision(
        action="finish",
        reasoning="Усі дані отримано"
    )

    result = pe.apply_replan_decision(
        state,
        decision
    )

    assert result["current_step"] == len(
        state["plan"]
    )


def test_apply_replan(state):
    state["current_step"] = 1

    decision = ReplanDecision(
        action="replan",
        updated_steps=[
            "Знайти криті пам'ятки",
            "Перерахувати бюджет"
        ],
        reasoning="Очікується дощ"
    )

    result = pe.apply_replan_decision(
        state,
        decision
    )

    assert result["plan"] == [
        "Перевірити погоду",
        "Знайти криті пам'ятки",
        "Перерахувати бюджет"
    ]

    assert result["current_step"] == 1
    assert result["replan_count"] == 1


def test_replan_preserves_original_state(state):
    original_plan = list(state["plan"])

    decision = ReplanDecision(
        action="replan",
        updated_steps=["Новий крок"],
        reasoning="Альтернативний план"
    )

    pe.apply_replan_decision(
        state,
        decision
    )

    assert state["plan"] == original_plan
    assert state["replan_count"] == 0


def test_max_replans_guard(state):
    state["replan_count"] = state[
        "max_replans"
    ]

    decision = ReplanDecision(
        action="replan",
        updated_steps=["Новий крок"],
        reasoning="Потрібна альтернатива"
    )

    result = pe.apply_replan_decision(
        state,
        decision
    )

    assert result["stop_reason"] == (
        "MAX_REPLANS_EXCEEDED"
    )


def test_replan_duplicate_steps(state):
    state["current_step"] = 1

    decision = ReplanDecision(
        action="replan",
        updated_steps=[
            "Перевірити погоду"
        ],
        reasoning="Повторення попереднього кроку"
    )

    result = pe.apply_replan_decision(
        state,
        decision
    )

    assert result["stop_reason"] == (
        "VALIDATION_ERROR"
    )


# ==================================================
# REPLANNER
# ==================================================


def test_replanner_continue(
    state_with_result,
    mock_replanner
):
    mock_replanner.invoke.return_value = (
        ReplanDecision(
            action="continue",
            reasoning="Крок виконано"
        )
    )

    result = pe.replanner_node(
        state_with_result
    )

    assert result["current_step"] == 1
    assert len(result["replan_history"]) == 1
    assert result["replan_history"][0][
        "action"
    ] == "continue"

    mock_replanner.invoke.assert_called_once()


def test_replanner_replan(
    state_with_result,
    mock_replanner
):
    mock_replanner.invoke.return_value = (
        ReplanDecision(
            action="replan",
            updated_steps=[
                "Альтернативний пошук"
            ],
            reasoning="Потрібен інший підхід"
        )
    )

    result = pe.replanner_node(
        state_with_result
    )

    assert result["replan_count"] == 1
    assert result["plan"] == [
        "Альтернативний пошук"
    ]


def test_replanner_automatic_finish(
    state_with_result,
    mock_replanner
):
    state_with_result["plan"] = [
        "Перевірити погоду"
    ]

    result = pe.replanner_node(
        state_with_result
    )

    assert result["current_step"] == 1

    assert result["replan_history"][0][
        "action"
    ] == "finish"

    mock_replanner.invoke.assert_not_called()


def test_replanner_timeout(
    state_with_result,
    mock_replanner
):
    state_with_result["elapsed_seconds"] = (
        pe.TIMEOUT_SECONDS
    )

    result = pe.replanner_node(
        state_with_result
    )

    assert result["stop_reason"] == (
        "TIMEOUT_EXCEEDED"
    )

    mock_replanner.invoke.assert_not_called()


def test_replanner_missing_results(
    state,
    mock_replanner
):
    result = pe.replanner_node(state)

    assert result["stop_reason"] == (
        "INTERNAL_ERROR"
    )

    mock_replanner.invoke.assert_not_called()


def test_replanner_exception(
    state_with_result,
    mock_replanner
):
    mock_replanner.invoke.side_effect = (
        RuntimeError("API error")
    )

    result = pe.replanner_node(
        state_with_result
    )

    assert result["stop_reason"] == (
        "INTERNAL_ERROR"
    )


# ==================================================
# REPLAN HISTORY
# ==================================================


def test_create_replan_log(state):
    decision = ReplanDecision(
        action="continue",
        reasoning="Крок виконано"
    )

    updates = pe.apply_replan_decision(
        state,
        decision
    )

    result = pe.create_replan_log(
        state,
        decision,
        updates
    )

    assert result["action"] == "continue"
    assert result["reasoning"] == "Крок виконано"
    assert result["applied"] is True
    assert result["previous_plan"] == state["plan"]


def test_blocked_replan_log(state):
    state["replan_count"] = state[
        "max_replans"
    ]

    decision = ReplanDecision(
        action="replan",
        updated_steps=["Новий крок"],
        reasoning="Альтернативний план"
    )

    updates = pe.apply_replan_decision(
        state,
        decision
    )

    result = pe.create_replan_log(
        state,
        decision,
        updates
    )

    assert result["applied"] is False


# ==================================================
# FINALIZER
# ==================================================


def test_finalizer_query(state_with_result):
    query = pe.build_finalizer_query(
        state_with_result
    )

    assert "22°C" in query
    assert state_with_result["goal"] in query


def test_finalizer_success(
    state_with_result,
    mock_finalizer
):
    mock_finalizer.invoke.return_value = (
        AIMessage(
            content="Ваш план подорожі готовий."
        )
    )

    result = pe.finalize_node(
        state_with_result
    )

    assert result["completed"] is True
    assert result["stop_reason"] is None
    assert result["final_answer"] == (
        "Ваш план подорожі готовий."
    )


def test_finalizer_empty_answer(
    state_with_result,
    mock_finalizer
):
    mock_finalizer.invoke.return_value = (
        AIMessage(content="")
    )

    result = pe.finalize_node(
        state_with_result
    )

    assert result["completed"] is False
    assert result["stop_reason"] == (
        "INTERNAL_ERROR"
    )


def test_finalizer_timeout(
    state,
    mock_finalizer
):
    state["elapsed_seconds"] = pe.TIMEOUT_SECONDS

    result = pe.finalize_node(state)

    assert result["stop_reason"] == (
        "TIMEOUT_EXCEEDED"
    )

    mock_finalizer.invoke.assert_not_called()


def test_finalizer_exception(
    state,
    mock_finalizer
):
    mock_finalizer.invoke.side_effect = (
        RuntimeError("API error")
    )

    result = pe.finalize_node(state)

    assert result["stop_reason"] == (
        "INTERNAL_ERROR"
    )


# ==================================================
# CONDITIONAL ROUTING
# ==================================================


def test_route_after_planner(state):
    assert pe.route_after_planner(state) == (
        "executor"
    )


def test_route_after_planner_empty_plan(state):
    state["plan"] = []

    assert pe.route_after_planner(state) == "end"


def test_route_after_planner_error(state):
    state["stop_reason"] = "INTERNAL_ERROR"

    assert pe.route_after_planner(state) == "end"


def test_route_after_executor(state):
    assert pe.route_after_executor(state) == (
        "replanner"
    )


def test_route_after_executor_error(state):
    state["stop_reason"] = "TIMEOUT_EXCEEDED"

    assert pe.route_after_executor(state) == "end"


def test_route_after_replanner_continue(state):
    assert pe.route_after_replanner(state) == (
        "executor"
    )


def test_route_after_replanner_finish(state):
    state["current_step"] = len(state["plan"])

    assert pe.route_after_replanner(state) == (
        "finalize"
    )


def test_route_after_replanner_error(state):
    state["stop_reason"] = "MAX_REPLANS_EXCEEDED"

    assert pe.route_after_replanner(state) == (
        "end"
    )


# ==================================================
# GRAPH INTEGRATION
# ==================================================


def test_graph_compilation():
    graph = pe.build_plan_execute_graph()

    assert graph is not None

    nodes = graph.get_graph().nodes

    assert "planner" in nodes
    assert "executor" in nodes
    assert "replanner" in nodes
    assert "finalize" in nodes


def test_full_workflow(
    mock_planner,
    mock_nested_graph,
    mock_replanner,
    mock_finalizer
):
    mock_planner.invoke.return_value = Plan(
        goal="Подорож до Барселони",
        steps=[
            "Перевірити погоду",
            "Знайти пам'ятки"
        ]
    )

    mock_replanner.invoke.return_value = (
        ReplanDecision(
            action="continue",
            reasoning="Крок виконано"
        )
    )

    mock_finalizer.invoke.return_value = (
        AIMessage(
            content="План подорожі готовий"
        )
    )

    result = pe.run_plan_execute(
        "Подорож до Барселони",
        save_log=False
    )

    assert result["completed"] is True
    assert result["stop_reason"] is None
    assert result["iteration_count"] == 2
    assert result["total_react_steps"] == 4
    assert result["replan_count"] == 0
    assert len(result["results"]) == 2
    assert len(result["replan_history"]) == 2

    assert result["final_answer"] == (
        "План подорожі готовий"
    )

    assert mock_nested_graph.invoke.call_count == 2

    mock_replanner.invoke.assert_called_once()


def test_workflow_stops_on_planner_error(
    mock_planner,
    mock_nested_graph,
    mock_finalizer
):
    mock_planner.invoke.side_effect = (
        RuntimeError("Planner failed")
    )

    result = pe.run_plan_execute(
        "Подорож до Барселони",
        save_log=False
    )

    assert result["completed"] is False
    assert result["stop_reason"] == (
        "INTERNAL_ERROR"
    )

    mock_nested_graph.invoke.assert_not_called()
    mock_finalizer.invoke.assert_not_called()


def test_run_exports_trajectory(
    monkeypatch,
    mock_planner,
    mock_nested_graph,
    mock_finalizer
):
    mock_planner.invoke.return_value = Plan(
        goal="Перевірити погоду",
        steps=["Перевірити погоду"]
    )

    mock_finalizer.invoke.return_value = (
        AIMessage(content="22°C, дощ")
    )

    mock_export = MagicMock()

    monkeypatch.setattr(
        pe,
        "export_trajectory",
        mock_export
    )

    result = pe.run_plan_execute(
        "Перевірити погоду"
    )

    assert result["completed"] is True

    mock_export.assert_called_once_with(
        agent_type="plan_execute",
        state=result
    )


def test_run_without_trajectory(
    monkeypatch,
    mock_planner,
    mock_nested_graph,
    mock_finalizer
):
    mock_planner.invoke.return_value = Plan(
        goal="Перевірити погоду",
        steps=["Перевірити погоду"]
    )

    mock_finalizer.invoke.return_value = (
        AIMessage(content="22°C, дощ")
    )

    mock_export = MagicMock()

    monkeypatch.setattr(
        pe,
        "export_trajectory",
        mock_export
    )

    result = pe.run_plan_execute(
        "Перевірити погоду",
        save_log=False
    )

    assert result["completed"] is True

    mock_export.assert_not_called()
