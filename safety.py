
import json

from time import monotonic
from typing import Any

from openai import APITimeoutError

from config import MAX_REPEATED_CALLS
from schemas import GuardedState
from errors import ErrorCode


# ==================================================
# STEP LIMIT
# ==================================================


def check_max_steps(
    state: GuardedState
) -> ErrorCode | None:
    """Перевіряє максимальну кількість кроків."""

    if state["step_count"] >= state["max_steps"]:
        return ErrorCode.MAX_STEPS_EXCEEDED

    return None


# ==================================================
# TIMEOUT
# ==================================================


def start_timer() -> float:
    """Запускає таймер виконання."""

    return monotonic()


def get_elapsed_time(
    started_at: float
) -> float:
    """Повертає час виконання операції."""

    return max(
        0.0,
        monotonic() - started_at
    )


def get_remaining_time(
    state: GuardedState
) -> float:
    """Повертає залишок доступного часу."""

    return max(
        0.0,
        state["timeout_seconds"]
        - state["elapsed_seconds"]
    )


def check_timeout(
    state: GuardedState
) -> ErrorCode | None:
    """Перевіряє перевищення ліміту часу."""

    if get_remaining_time(state) <= 0:
        return ErrorCode.TIMEOUT_EXCEEDED

    return None


def accumulate_elapsed_time(
    state: GuardedState,
    started_at: float
) -> float:
    """Додає час операції до загального часу."""

    return (
        state["elapsed_seconds"]
        + get_elapsed_time(started_at)
    )


def is_timeout_error(
    error: BaseException
) -> bool:
    """Розпізнає timeout у ланцюжку exceptions."""

    current_error: BaseException | None = error

    visited: set[int] = set()

    while current_error is not None:

        error_id = id(current_error)

        if error_id in visited:
            break

        visited.add(error_id)

        if isinstance(
            current_error,
            (TimeoutError, APITimeoutError)
        ):
            return True

        if type(current_error).__name__ in {
            "OpenAITimeoutError",
            "ReadTimeout",
            "ConnectTimeout",
            "WriteTimeout",
            "PoolTimeout"
        }:
            return True

        current_error = (
            current_error.__cause__
            or current_error.__context__
        )

    return False


# ==================================================
# REPEATED TOOL CALL DETECTION
# ==================================================


def create_tool_signature(
    tool_name: str,
    args: dict[str, Any]
) -> str:
    """Створює стабільну сигнатуру виклику tool."""

    return json.dumps(
        {
            "tool": tool_name,
            "args": args
        },
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str
    )


def get_repeated_call_count(
    state: GuardedState,
    signature: str
) -> int:
    """Підраховує послідовні однакові виклики."""

    if state["last_tool_signature"] == signature:
        return state["repeated_call_count"] + 1

    return 1


def check_repeated_tool_call(
    repeated_call_count: int
) -> ErrorCode | None:
    """Перевіряє зациклення викликів."""

    if repeated_call_count >= MAX_REPEATED_CALLS:
        return ErrorCode.REPEATED_TOOL_CALL

    return None


# ==================================================
# RAG LIMIT
# ==================================================


def check_rag_limit(
    state: GuardedState
) -> ErrorCode | None:
    """Перевіряє ліміт звернень до RAG."""

    if state["rag_call_count"] >= state["max_rag_calls"]:
        return ErrorCode.RAG_LIMIT_EXCEEDED

    return None


# ==================================================
# BOOKING SAFETY
# ==================================================


def check_duplicate_booking(
    state: GuardedState
) -> ErrorCode | None:
    """Запобігає повторному бронюванню."""

    if state["booking_completed"]:
        return ErrorCode.DUPLICATE_BOOKING

    return None


# ==================================================
# AGENT SAFETY
# ==================================================


def check_agent_safety(
    state: GuardedState
) -> ErrorCode | None:
    """Перевіряє безпеку перед LLM-викликом."""

    for guard in (
        check_timeout,
        check_max_steps
    ):
        error = guard(state)

        if error is not None:
            return error

    return None


# ==================================================
# TOOL SAFETY
# ==================================================


def check_tool_safety(
    state: GuardedState,
    tool_name: str,
    repeated_call_count: int
) -> ErrorCode | None:
    """Перевіряє безпеку перед викликом tool."""

    timeout_error = check_timeout(state)

    if timeout_error is not None:
        return timeout_error

    repeated_error = check_repeated_tool_call(
        repeated_call_count
    )

    if repeated_error is not None:
        return repeated_error

    if tool_name == "search_knowledge":
        return check_rag_limit(state)

    if tool_name == "booking_confirm":
        return check_duplicate_booking(state)

    return None
