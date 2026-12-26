import pytest

from typing import cast

from errors import ErrorCode

from schemas import GuardedState

from safety import (
    start_timer,
    get_elapsed_time,
    get_remaining_time,
    accumulate_elapsed_time,
    check_max_steps,
    check_timeout,
    create_tool_signature,
    get_repeated_call_count,
    check_repeated_tool_call,
    check_rag_limit,
    check_duplicate_booking,
    check_agent_safety,
    check_tool_safety,
    is_timeout_error
)


@pytest.fixture(autouse=True)
def safety_config(monkeypatch):
    monkeypatch.setattr(
        "safety.MAX_REPEATED_CALLS",
        3
    )


@pytest.fixture
def state() -> GuardedState:
    return cast(GuardedState, {
        "messages": [],
        "step_count": 0,
        "max_steps": 10,
        "elapsed_seconds": 0.0,
        "timeout_seconds": 120,
        "last_tool_signature": None,
        "repeated_call_count": 0,
        "tool_history": [],
        "rag_call_count": 0,
        "max_rag_calls": 2,
        "pending_tool_call": None,
        "approval_decision": None,
        "booking_completed": False,
        "completed": False,
        "stop_reason": None,
        "final_answer": None
    })


# ==================================================
# MAX STEPS
# ==================================================


@pytest.mark.parametrize(
    "step_count,expected",
    [
        (0, None),
        (5, None),
        (9, None),
        (10, ErrorCode.MAX_STEPS_EXCEEDED),
        (11, ErrorCode.MAX_STEPS_EXCEEDED)
    ]
)
def test_max_steps(state, step_count, expected):
    state["step_count"] = step_count

    assert check_max_steps(state) == expected


def test_custom_max_steps(state):
    state["max_steps"] = 3
    state["step_count"] = 3

    assert (
        check_max_steps(state)
        == ErrorCode.MAX_STEPS_EXCEEDED
    )


    # ==================================================
# TIMEOUT
# ==================================================


@pytest.mark.parametrize(
    "elapsed,expected",
    [
        (0, None),
        (60, None),
        (119.99, None),
        (120, ErrorCode.TIMEOUT_EXCEEDED),
        (121, ErrorCode.TIMEOUT_EXCEEDED)
    ]
)
def test_timeout(state, elapsed, expected):
    state["elapsed_seconds"] = elapsed

    assert check_timeout(state) == expected


@pytest.mark.parametrize(
    "elapsed,expected",
    [
        (0, 120),
        (45, 75),
        (119, 1),
        (120, 0),
        (150, 0)
    ]
)
def test_remaining_time(state, elapsed, expected):
    state["elapsed_seconds"] = elapsed

    assert get_remaining_time(state) == expected


def test_custom_timeout(state):
    state["timeout_seconds"] = 30
    state["elapsed_seconds"] = 30

    assert (
        check_timeout(state)
        == ErrorCode.TIMEOUT_EXCEEDED
    )

# ==================================================
# TIMER
# ==================================================


def test_start_timer(monkeypatch):
    monkeypatch.setattr(
        "safety.monotonic",
        lambda: 100.0
    )

    assert start_timer() == 100.0


def test_get_elapsed_time(monkeypatch):
    monkeypatch.setattr(
        "safety.monotonic",
        lambda: 105.5
    )

    assert get_elapsed_time(100.0) == 5.5


def test_elapsed_time_cannot_be_negative(monkeypatch):
    monkeypatch.setattr(
        "safety.monotonic",
        lambda: 95.0
    )

    assert get_elapsed_time(100.0) == 0.0


def test_accumulate_elapsed_time(
    monkeypatch,
    state
):
    state["elapsed_seconds"] = 20.0

    monkeypatch.setattr(
        "safety.monotonic",
        lambda: 105.5
    )

    result = accumulate_elapsed_time(
        state,
        100.0
    )

    assert result == 25.5


def test_accumulate_does_not_mutate_state(
    monkeypatch,
    state
):
    state["elapsed_seconds"] = 20.0

    monkeypatch.setattr(
        "safety.monotonic",
        lambda: 110.0
    )

    result = accumulate_elapsed_time(
        state,
        100.0
    )

    assert result == 30.0

    assert state["elapsed_seconds"] == 20.0


# ==================================================
# TOOL SIGNATURE
# ==================================================


def test_signature_is_deterministic():
    args = {
        "city": "Barcelona",
        "date": "2027-06-15"
    }

    first = create_tool_signature(
        "weather_lookup",
        args
    )

    second = create_tool_signature(
        "weather_lookup",
        args
    )

    assert first == second


def test_signature_ignores_key_order():
    first = create_tool_signature(
        "weather_lookup",
        {
            "city": "Barcelona",
            "date": "2027-06-15"
        }
    )

    second = create_tool_signature(
        "weather_lookup",
        {
            "date": "2027-06-15",
            "city": "Barcelona"
        }
    )

    assert first == second


def test_signature_different_arguments():
    first = create_tool_signature(
        "weather_lookup",
        {"city": "Barcelona"}
    )

    second = create_tool_signature(
        "weather_lookup",
        {"city": "Madrid"}
    )

    assert first != second


def test_signature_different_tools():
    args = {"city": "Barcelona"}

    first = create_tool_signature(
        "weather_lookup",
        args
    )

    second = create_tool_signature(
        "attraction_search",
        args
    )

    assert first != second


def test_signature_nested_arguments():
    first = create_tool_signature(
        "booking_confirm",
        {
            "dates": {
                "check_in": "2027-06-15",
                "check_out": "2027-06-18"
            }
        }
    )

    second = create_tool_signature(
        "booking_confirm",
        {
            "dates": {
                "check_out": "2027-06-18",
                "check_in": "2027-06-15"
            }
        }
    )

    assert first == second


def test_signature_preserves_unicode():
    signature = create_tool_signature(
        "weather_lookup",
        {"city": "Барселона"}
    )

    assert "Барселона" in signature


def test_signature_preserves_list_order():
    first = create_tool_signature(
        "example_tool",
        {"items": [1, 2, 3]}
    )

    second = create_tool_signature(
        "example_tool",
        {"items": [3, 2, 1]}
    )

    assert first != second


# ==================================================
# REPEATED TOOL CALLS
# ==================================================


def test_first_tool_call(state):
    assert get_repeated_call_count(
        state,
        "signature-a"
    ) == 1


def test_repeated_tool_call(state):
    state["last_tool_signature"] = "signature-a"
    state["repeated_call_count"] = 1

    assert get_repeated_call_count(
        state,
        "signature-a"
    ) == 2


def test_different_tool_resets_counter(state):
    state["last_tool_signature"] = "signature-a"
    state["repeated_call_count"] = 2

    assert get_repeated_call_count(
        state,
        "signature-b"
    ) == 1


@pytest.mark.parametrize(
    "count,expected",
    [
        (0, None),
        (1, None),
        (2, None),
        (3, ErrorCode.REPEATED_TOOL_CALL),
        (4, ErrorCode.REPEATED_TOOL_CALL)
    ]
)
def test_repeated_call_limit(count, expected):
    assert check_repeated_tool_call(
        count
    ) == expected


def test_custom_repeated_call_limit(monkeypatch):
    monkeypatch.setattr(
        "safety.MAX_REPEATED_CALLS",
        2
    )

    assert check_repeated_tool_call(1) is None

    assert (
        check_repeated_tool_call(2)
        == ErrorCode.REPEATED_TOOL_CALL
    )


def test_repeated_call_sequence(state):
    signature = create_tool_signature(
        "weather_lookup",
        {
            "city": "Barcelona",
            "date": "2027-06-15"
        }
    )

    for expected_count in range(1, 4):
        count = get_repeated_call_count(
            state,
            signature
        )

        assert count == expected_count

        error = check_repeated_tool_call(count)

        if expected_count < 3:
            assert error is None

        else:
            assert error == ErrorCode.REPEATED_TOOL_CALL

        state["last_tool_signature"] = signature
        state["repeated_call_count"] = count

# ==================================================
# RAG LIMIT
# ==================================================


@pytest.mark.parametrize(
    "count,expected",
    [
        (0, None),
        (1, None),
        (2, ErrorCode.RAG_LIMIT_EXCEEDED),
        (3, ErrorCode.RAG_LIMIT_EXCEEDED)
    ]
)
def test_rag_limit(state, count, expected):
    state["rag_call_count"] = count

    assert check_rag_limit(state) == expected


def test_custom_rag_limit(state):
    state["max_rag_calls"] = 1
    state["rag_call_count"] = 1

    assert (
        check_rag_limit(state)
        == ErrorCode.RAG_LIMIT_EXCEEDED
    )

# ==================================================
# DUPLICATE BOOKING
# ==================================================


def test_first_booking_allowed(state):
    assert check_duplicate_booking(state) is None


def test_duplicate_booking_blocked(state):
    state["booking_completed"] = True

    assert (
        check_duplicate_booking(state)
        == ErrorCode.DUPLICATE_BOOKING
    )

# ==================================================
# COMBINED AGENT SAFETY
# ==================================================


def test_agent_safety_allowed(state):
    assert check_agent_safety(state) is None


def test_agent_safety_max_steps(state):
    state["step_count"] = 10

    assert (
        check_agent_safety(state)
        == ErrorCode.MAX_STEPS_EXCEEDED
    )


def test_agent_safety_timeout(state):
    state["elapsed_seconds"] = 120

    assert (
        check_agent_safety(state)
        == ErrorCode.TIMEOUT_EXCEEDED
    )


def test_agent_safety_timeout_priority(state):
    state["step_count"] = 10
    state["elapsed_seconds"] = 120

    assert (
        check_agent_safety(state)
        == ErrorCode.TIMEOUT_EXCEEDED
    )


# ==================================================
# COMBINED TOOL SAFETY
# ==================================================


def test_tool_safety_allowed(state):
    assert check_tool_safety(
        state,
        "weather_lookup",
        1
    ) is None


def test_tool_safety_timeout(state):
    state["elapsed_seconds"] = 120

    assert check_tool_safety(
        state,
        "weather_lookup",
        1
    ) == ErrorCode.TIMEOUT_EXCEEDED


def test_tool_safety_repeated_call(state):
    assert check_tool_safety(
        state,
        "weather_lookup",
        3
    ) == ErrorCode.REPEATED_TOOL_CALL


def test_tool_safety_rag_allowed(state):
    assert check_tool_safety(
        state,
        "search_knowledge",
        1
    ) is None


def test_tool_safety_rag_blocked(state):
    state["rag_call_count"] = 2

    assert check_tool_safety(
        state,
        "search_knowledge",
        1
    ) == ErrorCode.RAG_LIMIT_EXCEEDED


def test_tool_safety_booking_allowed(state):
    assert check_tool_safety(
        state,
        "booking_confirm",
        1
    ) is None


def test_tool_safety_duplicate_booking(state):
    state["booking_completed"] = True

    assert check_tool_safety(
        state,
        "booking_confirm",
        1
    ) == ErrorCode.DUPLICATE_BOOKING


def test_tool_safety_timeout_priority(state):
    state["elapsed_seconds"] = 120
    state["booking_completed"] = True

    assert check_tool_safety(
        state,
        "booking_confirm",
        3
    ) == ErrorCode.TIMEOUT_EXCEEDED


def test_tool_safety_repeated_call_priority(state):
    state["rag_call_count"] = 2

    assert check_tool_safety(
        state,
        "search_knowledge",
        3
    ) == ErrorCode.REPEATED_TOOL_CALL


def test_rag_limit_does_not_block_domain_tools(state):
    state["rag_call_count"] = 2

    assert check_tool_safety(
        state,
        "weather_lookup",
        1
    ) is None


def test_booking_limit_does_not_block_domain_tools(state):
    state["booking_completed"] = True

    assert check_tool_safety(
        state,
        "attraction_search",
        1
    ) is None


def test_max_steps_does_not_block_current_tool(state):
    state["step_count"] = 10

    assert check_tool_safety(
        state,
        "weather_lookup",
        1
    ) is None

# ==================================================
# TIMEOUT ERROR DETECTION
# ==================================================


def test_is_timeout_error():

    assert is_timeout_error(
        TimeoutError("Request timed out")
    ) is True


def test_is_not_timeout_error():

    assert is_timeout_error(
        RuntimeError("Unexpected error")
    ) is False


def test_nested_timeout_error():

    outer_error = RuntimeError(
        "LLM invocation failed"
    )

    outer_error.__cause__ = TimeoutError(
        "Request timed out"
    )

    assert is_timeout_error(
        outer_error
    ) is True


def test_langchain_timeout_error():

    class OpenAITimeoutError(Exception):
        pass

    assert is_timeout_error(
        OpenAITimeoutError("Request timed out")
    ) is True


def test_circular_exception_chain():

    error = RuntimeError(
        "Unexpected error"
    )

    error.__cause__ = error

    assert is_timeout_error(error) is False