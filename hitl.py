"""Ризикова операція виконується лише після рішення людини."""
import json
from time import monotonic

from errors import ErrorCode
from logger import create_tool_log
from responses import error_response
from schemas import BookingInput, PlanExecuteState
from tools import RISKY_TOOL_MAP
from config import TIMEOUT_SECONDS


def human_approval_node(state: PlanExecuteState) -> dict:
    """Вузол після interrupt_before; без approve не виконує tool."""
    started = monotonic()
    pending = state.get("pending_tool_call")
    decision = state.get("approval_decision")

    if not pending or decision not in {"approve", "reject"}:
        return {
            "completed": False,
            "stop_reason": ErrorCode.APPROVAL_REQUIRED.value,
            "final_answer": "Потрібне явне підтвердження користувача.",
        }

    if decision == "reject":
        result = error_response(ErrorCode.BOOKING_REJECTED, "Операцію відхилено користувачем")
    elif state["booking_completed"]:
        result = error_response(ErrorCode.DUPLICATE_BOOKING, "Бронювання вже виконано; повтор заборонено")
    elif state["elapsed_seconds"] >= TIMEOUT_SECONDS:
        result = error_response(ErrorCode.TIMEOUT_EXCEEDED, "Вичерпано час виконання")
    elif pending["name"] != "booking_confirm":
        result = error_response(ErrorCode.TOOL_NOT_FOUND, "Недозволений ризиковий інструмент")
    else:
        try:
            args = BookingInput.model_validate(pending["args"]).model_dump(mode="json")
            # Єдина точка фактичного виклику з графа; лише mock-операція.
            result = RISKY_TOOL_MAP["booking_confirm"].invoke(args)
        except Exception:
            result = error_response(ErrorCode.VALIDATION_ERROR, "Некоректні параметри бронювання")

    elapsed = monotonic() - started
    entry = create_tool_log(
        step=state["total_react_steps"], tool_name=pending["name"],
        args=pending["args"], result=result, duration_ms=elapsed * 1000,
    )
    response = json.loads(result)
    success = response["status"] == "success"
    if success:
        data = response["data"]
        answer = (
            f"Симуляцію бронювання підтверджено: {data['hotel']}, "
            f"{data['check_in']} — {data['check_out']}, {data['nights']} ночей, "
            f"{data['total_cost']} UAH. ID: {data['booking_id']}. "
            "Реального бронювання та оплати не здійснено."
        )
        reason = None
    else:
        answer = response["error"]["message"]
        reason = response["error"]["code"]

    # Не повертаємося до replanner після бронювання, щоб не повторити операцію.
    results = list(state["results"])
    if results:
        results[-1] = {
            **results[-1],
            "status": "success" if success else "error",
            "answer": answer,
            "stop_reason": reason,
            "tool_history": [*results[-1]["tool_history"], entry],
        }
    return {
        "results": results,
        "tool_history": [*state["tool_history"], entry],
        "pending_tool_call": None,
        "booking_completed": success or state["booking_completed"],
        "completed": success,
        "stop_reason": reason,
        "final_answer": answer,
        "elapsed_seconds": state["elapsed_seconds"] + elapsed,
    }
