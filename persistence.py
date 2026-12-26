
import sqlite3

from pathlib import Path
from contextlib import contextmanager
from collections.abc import Generator
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver

from config import DB_PATH, MAX_PLAN_ITERATIONS

from schemas import PlanExecuteState

from plan_execute import (
    build_plan_execute_graph,
    create_plan_execute_state
)

from logger import export_trajectory


# ==================================================
# SQLITE CHECKPOINTER
# ==================================================


@contextmanager
def create_checkpointer(
    db_path: Path = DB_PATH
) -> Generator[SqliteSaver, None, None]:
    """Створює SQLite checkpointer для збереження стану."""

    db_path = Path(db_path)

    db_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    connection = sqlite3.connect(
        str(db_path),
        check_same_thread=False
    )

    try:
        checkpointer = SqliteSaver(connection)

        checkpointer.setup()

        yield checkpointer

    finally:
        connection.close()


# ==================================================
# THREAD CONFIGURATION
# ==================================================


def create_thread_config(
    thread_id: str,
    recursion_limit: int = MAX_PLAN_ITERATIONS * 2 + 5
) -> dict:
    """Створює конфігурацію окремої сесії."""

    thread_id = thread_id.strip()

    if not thread_id:
        raise ValueError(
            "thread_id не може бути порожнім"
        )

    if recursion_limit <= 0:
        raise ValueError(
            "recursion_limit має бути більше нуля"
        )

    return {
        "configurable": {
            "thread_id": thread_id
        },
        "recursion_limit": recursion_limit
    }


# ==================================================
# START SESSION
# ==================================================


def start_session(
    query: str,
    thread_id: str,
    db_path: Path = DB_PATH,
    interrupt_after: list[str] | None = None,
    save_log: bool = True
) -> PlanExecuteState:
    """Створює та запускає нову сесію агента."""

    query = query.strip()

    if not query:
        raise ValueError(
            "Запит не може бути порожнім"
        )

    config = create_thread_config(thread_id)

    with create_checkpointer(db_path) as checkpointer:

        graph = build_plan_execute_graph(
            checkpointer=checkpointer,
            interrupt_after=interrupt_after
        )

        snapshot = graph.get_state(config)

        # Захищаємо існуючу сесію від перезапису.
        if snapshot.values:
            raise ValueError(
                f"Сесія {thread_id} вже існує"
            )

        initial_state = create_plan_execute_state(
            query
        )

        result = graph.invoke(
            initial_state,
            config=config
        )

        if save_log:
            export_trajectory(
                agent_type="plan_execute",
                state=result,
                thread_id=config["configurable"]["thread_id"]
            )

        return result


# ==================================================
# RESUME SESSION
# ==================================================


def resume_session(
    thread_id: str,
    db_path: Path = DB_PATH,
    interrupt_after: list[str] | None = None,
    save_log: bool = True
) -> PlanExecuteState:
    """Відновлює призупинену сесію агента."""

    config = create_thread_config(thread_id)

    with create_checkpointer(db_path) as checkpointer:

        graph = build_plan_execute_graph(
            checkpointer=checkpointer,
            interrupt_after=interrupt_after
        )

        snapshot = graph.get_state(config)

        if not snapshot.values:
            raise ValueError(
                f"Сесію {thread_id} не знайдено"
            )

        # Якщо немає наступних nodes,
        # виконання вже завершилося.
        if not snapshot.next:
            raise ValueError(
                f"Сесія {thread_id} не має "
                "незавершених кроків"
            )

        if "human_approval" in snapshot.next:
            raise ValueError("Сесія очікує рішення: використайте approve або reject")

        # None означає продовження існуючого
        # workflow зі збереженого checkpoint.
        result = graph.invoke(
            None,
            config=config
        )

        if save_log:
            export_trajectory(
                agent_type="plan_execute",
                state=result,
                thread_id=config["configurable"]["thread_id"]
            )

        return result


# ==================================================
# INSPECT SESSION
# ==================================================


def inspect_session(
    thread_id: str,
    db_path: Path = DB_PATH
) -> dict[str, Any]:
    """Повертає збережений стан без запуску агента."""

    config = create_thread_config(thread_id)

    with create_checkpointer(db_path) as checkpointer:

        graph = build_plan_execute_graph(
            checkpointer=checkpointer
        )

        snapshot = graph.get_state(config)

        if not snapshot.values:
            raise ValueError(
                f"Сесію {thread_id} не знайдено"
            )

        state = snapshot.values

        return {
            "thread_id": config["configurable"]["thread_id"],
            "goal": state["goal"],
            "plan": state["plan"],
            "current_step": state["current_step"],
            "results": state["results"],
            "iteration_count": state["iteration_count"],
            "replan_count": state["replan_count"],
            "total_react_steps": state["total_react_steps"],
            "elapsed_seconds": state["elapsed_seconds"],
            "tool_calls": len(state["tool_history"]),
            "rag_calls": state.get("rag_call_count", 0),
            "pending_tool_call": state.get("pending_tool_call"),
            "approval_decision": state.get("approval_decision"),
            "booking_completed": state.get("booking_completed", False),
            "completed": state["completed"],
            "stop_reason": state["stop_reason"],
            "final_answer": state["final_answer"],
            "next_nodes": list(snapshot.next),
            "is_paused": bool(snapshot.next),
            "checkpoint_id": snapshot.config.get(
                "configurable", {}
            ).get("checkpoint_id")
        }

def update_session(
    query: str,
    thread_id: str,
    db_path: Path = DB_PATH,
    save_log: bool = True
) -> PlanExecuteState:
    """Оновлює параметри подорожі в наявній сесії."""

    query = query.strip()

    if not query:
        raise ValueError("Запит не може бути порожнім")

    config = create_thread_config(thread_id)

    with create_checkpointer(db_path) as checkpointer:
        graph = build_plan_execute_graph(
            checkpointer=checkpointer
        )

        snapshot = graph.get_state(config)

        if not snapshot.values:
            raise ValueError(
                f"Сесію {thread_id} не знайдено"
            )

        if snapshot.next:
            raise ValueError(
                f"Сесія {thread_id} має незавершені кроки"
            )

        if not snapshot.values["completed"]:
            raise ValueError(
                f"Сесія {thread_id} не завершена успішно"
            )

        # Створюємо новий стан для оновленого запиту
        initial_state = create_plan_execute_state(query)

        # Зберігаємо інформацію про попереднє бронювання
        initial_state["booking_completed"] = (
            snapshot.values["booking_completed"]
        )

        # Запускаємо граф у межах наявної сесії
        result = graph.invoke(
            initial_state,
            config=config
        )

        if save_log:
            export_trajectory(
                agent_type="plan_execute",
                state=result,
                thread_id=config["configurable"]["thread_id"]
            )

        return result

def submit_approval(
    thread_id: str,
    decision: str,
    db_path: Path = DB_PATH,
    save_log: bool = True,
) -> PlanExecuteState:
    """Зберігає явне рішення і відновлює лише очікуваний HITL-вузол."""
    if decision not in {"approve", "reject"}:
        raise ValueError("Дозволені рішення: approve, reject")
    config = create_thread_config(thread_id)
    with create_checkpointer(db_path) as checkpointer:
        graph = build_plan_execute_graph(checkpointer=checkpointer)
        snapshot = graph.get_state(config)
        if (
            not snapshot.values
            or snapshot.next != ("human_approval",)
            or not snapshot.values.get("pending_tool_call")
            or snapshot.values.get("approval_decision") is not None
        ):
            raise ValueError("Сесія не очікує підтвердження користувача")
        # Зберігаємо рішення у checkpoint ДО виконання інструмента.
        updated_config = graph.update_state(
            config, {"approval_decision": decision}, as_node="executor"
        )
        # interrupt_before вже відбувся; лише ця команда може його пройти.
        # Сам вузол додатково перевіряє рішення і захищає від повторів.
        result = graph.invoke(None, config={
            **updated_config, "recursion_limit": config["recursion_limit"]
        }, interrupt_before=[])
        if save_log:
            export_trajectory(
                agent_type="plan_execute", state=result, thread_id=thread_id
            )
        return result
