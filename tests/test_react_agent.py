import json

import pytest

from unittest.mock import MagicMock

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage
)

from errors import ErrorCode

from react_agent import (
    create_initial_state,
    stop_agent,
    execute_tool,
    normalize_tool_args,
    agent_node,
    tools_node,
    route_after_agent,
    route_after_tools,
    build_react_graph,
    run_react
)

@pytest.fixture
def mock_llm(monkeypatch):
    """Замінює реальну LLM контрольованим mock-об'єктом."""

    model = MagicMock()

    model.bind_tools.return_value = model
    model.bind.return_value = model

    monkeypatch.setattr(
        "react_agent.llm",
        model
    )

    return model


def make_tool_call(
    name: str,
    args: dict,
    call_id: str = "call-001"
) -> AIMessage:
    """Створює симульовану відповідь LLM із tool call."""

    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": name,
                "args": args,
                "id": call_id,
                "type": "tool_call"
            }
        ]
    )


# ==================================================
# INITIAL STATE
# ==================================================


def test_initial_state():
    state = create_initial_state(
        "Сплануй подорож"
    )

    assert state["step_count"] == 0
    assert state["max_steps"] == 10
    assert state["timeout_seconds"] == 120
    assert state["elapsed_seconds"] == 0
    assert state["completed"] is False
    assert state["stop_reason"] is None
    assert state["final_answer"] is None


def test_initial_state_messages():
    state = create_initial_state(
        "Подорож до Барселони"
    )

    assert len(state["messages"]) == 1

    assert isinstance(
        state["messages"][0],
        HumanMessage
    )

    assert (
        state["messages"][0].content
        == "Подорож до Барселони"
    )


def test_initial_state_empty_history():
    state = create_initial_state("Test")

    assert state["tool_history"] == []
    assert state["rag_call_count"] == 0
    assert state["repeated_call_count"] == 0
    assert state["last_tool_signature"] is None


def test_initial_state_booking():
    state = create_initial_state("Test")

    assert state["booking_completed"] is False
    assert state["pending_tool_call"] is None
    assert state["approval_decision"] is None


def test_initial_states_are_independent():
    first = create_initial_state("First")
    second = create_initial_state("Second")

    first["messages"].append(
        AIMessage(content="Test")
    )

    assert len(first["messages"]) == 2
    assert len(second["messages"]) == 1

# ==================================================
# STOP AGENT
# ==================================================


@pytest.mark.parametrize(
    "error_code",
    [
        ErrorCode.MAX_STEPS_EXCEEDED,
        ErrorCode.TIMEOUT_EXCEEDED,
        ErrorCode.REPEATED_TOOL_CALL,
        ErrorCode.INTERNAL_ERROR
    ]
)
def test_stop_agent(error_code):
    result = stop_agent(error_code)

    assert result["completed"] is False
    assert result["final_answer"] is None
    assert result["stop_reason"] == error_code.value


# ==================================================
# TOOL EXECUTOR
# ==================================================


def test_execute_valid_tool():
    result = json.loads(
        execute_tool(
            "weather_lookup",
            {
                "city": "Barcelona",
                "date": "2027-06-15"
            }
        )
    )

    assert result["status"] == "success"
    assert result["data"]["temperature_c"] == 26


def test_execute_unknown_tool():
    result = json.loads(
        execute_tool(
            "unknown_tool",
            {}
        )
    )

    assert result["status"] == "error"

    assert (
        result["error"]["code"]
        == "TOOL_NOT_FOUND"
    )


def test_execute_invalid_arguments():
    result = json.loads(
        execute_tool(
            "weather_lookup",
            {
                "city": "Barcelona",
                "date": "invalid-date"
            }
        )
    )

    assert result["status"] == "error"

    assert (
        result["error"]["code"]
        == "VALIDATION_ERROR"
    )


def test_execute_domain_error():
    result = json.loads(
        execute_tool(
            "weather_lookup",
            {
                "city": "Barcelona",
                "date": "2027-12-25"
            }
        )
    )

    assert result["status"] == "error"

    assert (
        result["error"]["code"]
        == "WEATHER_NOT_FOUND"
    )


def test_execute_tool_exception(monkeypatch):
    tool = MagicMock()

    tool.invoke.side_effect = RuntimeError(
        "Unexpected error"
    )

    monkeypatch.setitem(
        __import__("react_agent").DOMAIN_TOOL_MAP,
        "broken_tool",
        tool
    )

    result = json.loads(
        execute_tool("broken_tool", {})
    )

    assert result["status"] == "error"

    assert (
        result["error"]["code"]
        == "TOOL_EXECUTION_ERROR"
    )


def test_execute_invalid_tool_response(monkeypatch):
    tool = MagicMock()

    tool.invoke.return_value = "invalid JSON"

    monkeypatch.setitem(
        __import__("react_agent").DOMAIN_TOOL_MAP,
        "broken_tool",
        tool
    )

    result = json.loads(
        execute_tool("broken_tool", {})
    )

    assert result["status"] == "error"

    assert (
        result["error"]["code"]
        == "VALIDATION_ERROR"
    )


def test_risky_tool_not_available():
    result = json.loads(
        execute_tool(
            "booking_confirm",
            {
                "hotel": "Barcelona Central Hotel",
                "dates": {
                    "check_in": "2027-06-15",
                    "check_out": "2027-06-18"
                },
                "total_cost": 12000
            }
        )
    )

    assert result["status"] == "error"

    assert (
        result["error"]["code"]
        == "TOOL_NOT_FOUND"
    )

# ==================================================
# ARGUMENT NORMALIZATION
# ==================================================


def test_normalize_weather_args():
    result = normalize_tool_args(
        "weather_lookup",
        {
            "city": " Barcelona ",
            "date": "2027-06-15"
        }
    )

    assert result == {
        "city": "barcelona",
        "date": "2027-06-15"
    }


def test_normalize_currency_args():
    result = normalize_tool_args(
        "currency_converter",
        {
            "amount": 500,
            "from_currency": "eur",
            "to_currency": "uah"
        }
    )

    assert result == {
        "amount": 500.0,
        "from_currency": "EUR",
        "to_currency": "UAH"
    }


def test_normalize_unknown_tool():
    args = {"value": 123}

    result = normalize_tool_args(
        "unknown_tool",
        args
    )

    assert result == args


def test_normalize_invalid_args():
    args = {
        "city": "Barcelona",
        "date": "invalid-date"
    }

    result = normalize_tool_args(
        "weather_lookup",
        args
    )

    assert result == args


def test_normalize_default_category():
    result = normalize_tool_args(
        "attraction_search",
        {"city": "Barcelona"}
    )

    assert result == {
        "city": "barcelona",
        "category": "all"
    }


# ==================================================
# AGENT NODE
# ==================================================


def test_agent_returns_final_answer(mock_llm):
    mock_llm.invoke.return_value = AIMessage(
        content="Подорож сплановано"
    )

    state = create_initial_state("Test")

    result = agent_node(state)

    assert result["completed"] is True
    assert result["step_count"] == 1

    assert (
        result["final_answer"]
        == "Подорож сплановано"
    )


def test_agent_requests_tool(mock_llm):
    mock_llm.invoke.return_value = make_tool_call(
        "weather_lookup",
        {
            "city": "Barcelona",
            "date": "2027-06-15"
        }
    )

    state = create_initial_state("Test")

    result = agent_node(state)

    assert result["step_count"] == 1

    assert (
        result["messages"][0].tool_calls[0]["name"]
        == "weather_lookup"
    )

    assert result.get("completed", False) is False


def test_agent_max_steps(mock_llm):
    state = create_initial_state("Test")

    state["step_count"] = 10

    result = agent_node(state)

    assert (
        result["stop_reason"]
        == "MAX_STEPS_EXCEEDED"
    )

    mock_llm.invoke.assert_not_called()


def test_agent_timeout_before_invocation(mock_llm):
    state = create_initial_state("Test")

    state["elapsed_seconds"] = 120

    result = agent_node(state)

    assert (
        result["stop_reason"]
        == "TIMEOUT_EXCEEDED"
    )

    mock_llm.invoke.assert_not_called()


def test_agent_timeout_after_invocation(
    mock_llm,
    monkeypatch
):
    mock_llm.invoke.return_value = AIMessage(
        content="Late response"
    )

    monkeypatch.setattr(
        "react_agent.accumulate_elapsed_time",
        lambda state, started_at: 121.0
    )

    state = create_initial_state("Test")

    result = agent_node(state)

    assert result["completed"] is False
    assert result["step_count"] == 1

    assert (
        result["stop_reason"]
        == "TIMEOUT_EXCEEDED"
    )


def test_agent_handles_llm_exception(mock_llm):
    mock_llm.invoke.side_effect = RuntimeError(
        "LLM error"
    )

    state = create_initial_state("Test")

    result = agent_node(state)

    assert result["completed"] is False
    assert result["step_count"] == 1

    assert (
        result["stop_reason"]
        == "INTERNAL_ERROR"
    )


def test_agent_handles_timeout_exception(mock_llm):
    mock_llm.invoke.side_effect = TimeoutError(
        "Request timed out"
    )

    state = create_initial_state("Test")

    result = agent_node(state)

    assert result["completed"] is False

    assert (
        result["stop_reason"]
        == "TIMEOUT_EXCEEDED"
    )

# ==================================================
# FULL REACT GRAPH
# ==================================================


def test_react_single_tool(mock_llm):
    mock_llm.invoke.side_effect = [
        make_tool_call(
            "weather_lookup",
            {
                "city": "Barcelona",
                "date": "2027-06-15"
            }
        ),
        AIMessage(
            content="Температура 26°C"
        )
    ]

    result = run_react(
        "Яка погода у Барселоні?",
        save_log=False
    )

    assert result["completed"] is True
    assert result["step_count"] == 2
    assert result["stop_reason"] is None
    assert len(result["tool_history"]) == 1

    assert (
        result["tool_history"][0]["tool_name"]
        == "weather_lookup"
    )

    assert (
        result["tool_history"][0]["status"]
        == "success"
    )

    assert result["final_answer"] == "Температура 26°C"

    assert mock_llm.invoke.call_count == 2


def test_react_multiple_tools(mock_llm):
    mock_llm.invoke.side_effect = [
        make_tool_call(
            "budget_calculator",
            {
                "items": [
                    {
                        "name": "Hotel",
                        "cost": 200
                    },
                    {
                        "name": "Food",
                        "cost": 150
                    },
                    {
                        "name": "Transport",
                        "cost": 50
                    }
                ]
            },
            "call-001"
        ),
        make_tool_call(
            "currency_converter",
            {
                "amount": 400,
                "from_currency": "EUR",
                "to_currency": "UAH"
            },
            "call-002"
        ),
        AIMessage(
            content="Бюджет: 18260.87 UAH"
        )
    ]

    result = run_react(
        "Розрахуй бюджет",
        save_log=False
    )

    assert result["completed"] is True
    assert result["step_count"] == 3
    assert len(result["tool_history"]) == 2

    history = result["tool_history"]

    assert history[0]["tool_name"] == "budget_calculator"
    assert history[1]["tool_name"] == "currency_converter"

    budget = json.loads(
        history[0]["result"]
    )

    currency = json.loads(
        history[1]["result"]
    )

    assert budget["data"]["total_cost"] == 400

    assert (
        currency["data"]["converted_amount"]
        == 18260.87
    )

    assert result["stop_reason"] is None


def test_react_message_history(mock_llm):
    mock_llm.invoke.side_effect = [
        make_tool_call(
            "weather_lookup",
            {
                "city": "Barcelona",
                "date": "2027-06-15"
            },
            "weather-001"
        ),
        AIMessage(
            content="26°C"
        )
    ]

    result = run_react(
        "Weather",
        save_log=False
    )

    messages = result["messages"]

    assert len(messages) == 4

    assert isinstance(messages[0], HumanMessage)
    assert isinstance(messages[1], AIMessage)
    assert isinstance(messages[2], ToolMessage)
    assert isinstance(messages[3], AIMessage)

    assert messages[2].tool_call_id == "weather-001"

    second_invocation = (
        mock_llm.invoke.call_args_list[1]
    )

    sent_messages = second_invocation.args[0]

    assert any(
        isinstance(message, ToolMessage)
        for message in sent_messages
    )


def test_react_without_tools(mock_llm):
    mock_llm.invoke.return_value = AIMessage(
        content="Вітаю! Я туристичний асистент."
    )

    result = run_react(
        "Привіт",
        save_log=False
    )

    assert result["completed"] is True
    assert result["step_count"] == 1
    assert result["tool_history"] == []
    assert result["stop_reason"] is None


def test_react_handles_domain_error(mock_llm):
    mock_llm.invoke.side_effect = [
        make_tool_call(
            "weather_lookup",
            {
                "city": "Barcelona",
                "date": "2027-12-25"
            }
        ),
        AIMessage(
            content="Прогноз відсутній"
        )
    ]

    result = run_react(
        "Яка погода 25 грудня?",
        save_log=False
    )

    assert result["completed"] is True
    assert result["step_count"] == 2
    assert result["stop_reason"] is None

    entry = result["tool_history"][0]

    assert entry["status"] == "error"

    assert (
        entry["error_code"]
        == "WEATHER_NOT_FOUND"
    )

    assert result["final_answer"] == "Прогноз відсутній"


def test_react_recovers_after_validation_error(
    mock_llm
):
    mock_llm.invoke.side_effect = [
        make_tool_call(
            "weather_lookup",
            {
                "city": "Barcelona",
                "date": "invalid"
            },
            "call-001"
        ),
        make_tool_call(
            "weather_lookup",
            {
                "city": "Barcelona",
                "date": "2027-06-15"
            },
            "call-002"
        ),
        AIMessage(
            content="Температура 26°C"
        )
    ]

    result = run_react(
        "Перевір погоду",
        save_log=False
    )

    assert result["completed"] is True
    assert result["step_count"] == 3

    history = result["tool_history"]

    assert len(history) == 2
    assert history[0]["status"] == "error"

    assert (
        history[0]["error_code"]
        == "VALIDATION_ERROR"
    )

    assert history[1]["status"] == "success"
    assert result["stop_reason"] is None


# ==================================================
# SAFETY INTEGRATION
# ==================================================


def test_react_max_steps_limit(mock_llm):
    mock_llm.invoke.side_effect = [
        make_tool_call(
            "currency_converter",
            {
                "amount": index + 1,
                "from_currency": "EUR",
                "to_currency": "UAH"
            },
            f"call-{index}"
        )
        for index in range(10)
    ]

    result = run_react(
        "Infinite task",
        save_log=False
    )

    assert result["completed"] is False
    assert result["step_count"] == 10
    assert len(result["tool_history"]) == 10

    assert (
        result["stop_reason"]
        == "MAX_STEPS_EXCEEDED"
    )

    assert mock_llm.invoke.call_count == 10


def test_react_repeated_tool_calls(mock_llm):
    mock_llm.invoke.side_effect = [
        make_tool_call(
            "weather_lookup",
            {
                "city": "Barcelona",
                "date": "2027-06-15"
            },
            f"call-{index}"
        )
        for index in range(3)
    ]

    result = run_react(
        "Repeated task",
        save_log=False
    )

    assert result["completed"] is False
    assert result["step_count"] == 3

    assert (
        result["stop_reason"]
        == "REPEATED_TOOL_CALL"
    )

    history = result["tool_history"]

    assert len(history) == 3
    assert history[0]["status"] == "success"
    assert history[1]["status"] == "success"
    assert history[2]["status"] == "error"

    assert (
        history[2]["error_code"]
        == "REPEATED_TOOL_CALL"
    )


def test_react_repeated_normalized_calls(mock_llm):
    cities = [
        "Barcelona",
        "barcelona",
        " BARCELONA "
    ]

    mock_llm.invoke.side_effect = [
        make_tool_call(
            "weather_lookup",
            {
                "city": city,
                "date": "2027-06-15"
            },
            f"call-{index}"
        )
        for index, city in enumerate(cities)
    ]

    result = run_react(
        "Repeated normalized task",
        save_log=False
    )

    assert result["completed"] is False

    assert (
        result["stop_reason"]
        == "REPEATED_TOOL_CALL"
    )

    assert result["repeated_call_count"] == 3

def test_react_timeout_before_execution(mock_llm):
    state = create_initial_state("Timeout test")

    state["elapsed_seconds"] = 120.0

    graph = build_react_graph()

    result = graph.invoke(state)

    assert result["completed"] is False
    assert result["step_count"] == 0

    assert (
        result["stop_reason"]
        == "TIMEOUT_EXCEEDED"
    )

    mock_llm.invoke.assert_not_called()

def test_react_timeout_during_execution(
    mock_llm,
    monkeypatch
):
    mock_llm.invoke.return_value = AIMessage(
        content="Late answer"
    )

    monkeypatch.setattr(
        "react_agent.accumulate_elapsed_time",
        lambda state, started_at: 121.0
    )

    result = run_react(
        "Timeout task",
        save_log=False
    )

    assert result["completed"] is False
    assert result["step_count"] == 1
    assert result["elapsed_seconds"] == 121.0

    assert (
        result["stop_reason"]
        == "TIMEOUT_EXCEEDED"
    )

    assert result["final_answer"] is None


# ==================================================
# TRAJECTORY INTEGRATION
# ==================================================


def test_react_exports_trajectory(
    mock_llm,
    monkeypatch
):
    mock_llm.invoke.return_value = AIMessage(
        content="Final answer"
    )

    export_mock = MagicMock()

    monkeypatch.setattr(
        "react_agent.export_trajectory",
        export_mock
    )

    result = run_react(
        "Test",
        save_log=True
    )

    export_mock.assert_called_once()

    kwargs = export_mock.call_args.kwargs

    assert kwargs["agent_type"] == "react"
    assert kwargs["state"] == result


def test_react_skips_trajectory_export(
    mock_llm,
    monkeypatch
):
    mock_llm.invoke.return_value = AIMessage(
        content="Final answer"
    )

    export_mock = MagicMock()

    monkeypatch.setattr(
        "react_agent.export_trajectory",
        export_mock
    )

    run_react(
        "Test",
        save_log=False
    )

    export_mock.assert_not_called()