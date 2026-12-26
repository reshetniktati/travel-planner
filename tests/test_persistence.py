from pathlib import Path

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver

from config import MAX_PLAN_ITERATIONS
from persistence import (
    create_checkpointer,
    create_thread_config,
    start_session,
    inspect_session,
    resume_session,
    update_session,
)

from unittest.mock import MagicMock

from langchain_core.messages import AIMessage, HumanMessage

import plan_execute as pe

from schemas import Plan, ReplanDecision


# ==========================================================
# CHECKPOINTER TESTS
# ==========================================================


def test_create_checkpointer(tmp_path: Path):

    db_path = tmp_path / "test.db"

    with create_checkpointer(db_path) as checkpointer:

        assert isinstance(checkpointer, SqliteSaver)
        assert db_path.exists()


def test_create_checkpointer_nested_directory(tmp_path: Path):

    db_path = tmp_path / "nested" / "test.db"

    with create_checkpointer(db_path):

        assert db_path.exists()
        assert db_path.parent.exists()


def test_reopen_checkpointer(tmp_path: Path):

    db_path = tmp_path / "test.db"

    with create_checkpointer(db_path) as checkpointer:

        assert isinstance(checkpointer, SqliteSaver)

    with create_checkpointer(db_path) as checkpointer:

        assert isinstance(checkpointer, SqliteSaver)
        assert db_path.exists()


# ==========================================================
# THREAD CONFIG TESTS
# ==========================================================


def test_create_thread_config():

    config = create_thread_config("trip-001")

    assert config["configurable"]["thread_id"] == "trip-001"
    assert config["recursion_limit"] == (
        MAX_PLAN_ITERATIONS * 2 + 5
    )


def test_create_thread_config_strips_whitespace():

    config = create_thread_config("  trip-001  ")

    assert config["configurable"]["thread_id"] == "trip-001"


def test_create_thread_config_custom_recursion_limit():

    config = create_thread_config(
        thread_id="trip-001",
        recursion_limit=50
    )

    assert config["recursion_limit"] == 50


@pytest.mark.parametrize("thread_id", [
    "",
    " ",
    "   ",
    "\n",
    "\t",
])
def test_create_thread_config_invalid_thread_id(thread_id):

    with pytest.raises(
        ValueError,
        match="thread_id не може бути порожнім"
    ):
        create_thread_config(thread_id)


@pytest.mark.parametrize("recursion_limit", [
    0,
    -1,
    -10,
])
def test_create_thread_config_invalid_recursion_limit(
    recursion_limit
):

    with pytest.raises(
        ValueError,
        match="recursion_limit має бути більше нуля"
    ):
        create_thread_config(
            thread_id="trip-001",
            recursion_limit=recursion_limit
        )



# ==========================================================
# MOCK LLM FIXTURE
# ==========================================================


@pytest.fixture
def mock_agent(monkeypatch):

    planner = MagicMock()
    planner.bind.return_value = planner
    planner.invoke.return_value = Plan(
        goal="Перевірити погоду в Барселоні",
        steps=["Отримати прогноз погоди"]
    )

    replanner = MagicMock()
    replanner.bind.return_value = replanner
    replanner.invoke.return_value = ReplanDecision(
        action="finish",
        reasoning="Усі необхідні дані отримано"
    )

    finalizer = MagicMock()
    finalizer.bind.return_value = finalizer
    finalizer.invoke.return_value = AIMessage(
        content="План подорожі готовий"
    )

    def mock_executor(state):

        current_step = state["current_step"]

        step_result = {
            "step_index": current_step,
            "step": state["plan"][current_step],
            "status": "success",
            "answer": "Прогноз погоди отримано",
            "tool_history": [],
            "react_steps": 1,
            "elapsed_seconds": 0.01,
            "stop_reason": None
        }

        return {
            "results": [
                *state["results"],
                step_result
            ],
            "iteration_count": state["iteration_count"] + 1,
            "total_react_steps": state["total_react_steps"] + 1,
            "elapsed_seconds": state["elapsed_seconds"] + 0.01
        }

    monkeypatch.setattr(pe, "planner_llm", planner)
    monkeypatch.setattr(pe, "replanner_llm", replanner)
    monkeypatch.setattr(pe, "llm", finalizer)
    monkeypatch.setattr(pe, "executor_node", mock_executor)

    return {
        "planner": planner,
        "replanner": replanner,
        "finalizer": finalizer
    }


# ==========================================================
# START SESSION TESTS
# ==========================================================


def test_start_session(tmp_path, mock_agent):

    db_path = tmp_path / "test.db"

    result = start_session(
        query="Перевір погоду в Барселоні",
        thread_id="trip-001",
        db_path=db_path,
        save_log=False
    )

    assert result["completed"] is True
    assert result["stop_reason"] is None
    assert result["iteration_count"] == 1
    assert result["final_answer"] == "План подорожі готовий"
    assert db_path.exists()


def test_start_session_duplicate_thread(tmp_path, mock_agent):

    db_path = tmp_path / "test.db"

    start_session(
        query="Перевір погоду",
        thread_id="trip-001",
        db_path=db_path,
        save_log=False
    )

    with pytest.raises(ValueError, match="вже існує"):

        start_session(
            query="Новий запит",
            thread_id="trip-001",
            db_path=db_path,
            save_log=False
        )


@pytest.mark.parametrize("query", ["", " ", "\n"])
def test_start_session_empty_query(tmp_path, query):

    with pytest.raises(
        ValueError,
        match="Запит не може бути порожнім"
    ):

        start_session(
            query=query,
            thread_id="trip-001",
            db_path=tmp_path / "test.db",
            save_log=False
        )


# ==========================================================
# INSPECT SESSION TESTS
# ==========================================================


def test_inspect_session(tmp_path, mock_agent):

    db_path = tmp_path / "test.db"

    start_session(
        query="Перевір погоду",
        thread_id="trip-001",
        db_path=db_path,
        save_log=False
    )

    session = inspect_session(
        thread_id="trip-001",
        db_path=db_path
    )

    assert session["thread_id"] == "trip-001"
    assert session["completed"] is True
    assert session["iteration_count"] == 1
    assert session["is_paused"] is False
    assert session["next_nodes"] == []
    assert session["checkpoint_id"] is not None
    assert len(session["results"]) == 1


def test_inspect_session_not_found(tmp_path):

    with pytest.raises(ValueError, match="не знайдено"):

        inspect_session(
            thread_id="unknown-thread",
            db_path=tmp_path / "test.db"
        )


# ==========================================================
# RESUME SESSION TESTS
# ==========================================================


def test_resume_session(tmp_path, mock_agent):

    db_path = tmp_path / "test.db"

    # Призупиняємо граф після виконання Executor
    result = start_session(
        query="Перевір погоду в Барселоні",
        thread_id="trip-001",
        db_path=db_path,
        interrupt_after=["executor"],
        save_log=False
    )

    assert result["completed"] is False
    assert result["iteration_count"] == 1

    before = inspect_session(
        thread_id="trip-001",
        db_path=db_path
    )

    assert before["is_paused"] is True
    assert before["next_nodes"] == ["replanner"]

    # Відновлюємо виконання зі збереженого checkpoint
    resumed = resume_session(
        thread_id="trip-001",
        db_path=db_path,
        save_log=False
    )

    after = inspect_session(
        thread_id="trip-001",
        db_path=db_path
    )

    assert resumed["completed"] is True
    assert resumed["stop_reason"] is None

    assert after["is_paused"] is False
    assert after["next_nodes"] == []

    # Executor не повинен виконуватися повторно
    assert after["iteration_count"] == 1
    assert after["results"] == before["results"]

    # Створено новий checkpoint
    assert after["checkpoint_id"] != before["checkpoint_id"]

    # Planner також не запускається повторно
    assert mock_agent["planner"].invoke.call_count == 1


def test_resume_session_not_found(tmp_path):

    with pytest.raises(ValueError, match="не знайдено"):

        resume_session(
            thread_id="unknown-thread",
            db_path=tmp_path / "test.db",
            save_log=False
        )


def test_resume_completed_session(tmp_path, mock_agent):

    db_path = tmp_path / "test.db"

    start_session(
        query="Перевір погоду",
        thread_id="trip-001",
        db_path=db_path,
        save_log=False
    )

    with pytest.raises(
        ValueError,
        match="не має незавершених кроків"
    ):

        resume_session(
            thread_id="trip-001",
            db_path=db_path,
            save_log=False
        )


# ==========================================================
# THREAD ISOLATION TESTS
# ==========================================================


def test_thread_isolation(tmp_path, mock_agent):

    db_path = tmp_path / "test.db"

    mock_agent["planner"].invoke.return_value = Plan(
        goal="Подорож до Барселони",
        steps=["Перевірити погоду в Барселоні"]
    )

    start_session(
        query="Подорож до Барселони",
        thread_id="trip-001",
        db_path=db_path,
        save_log=False
    )

    first_before = inspect_session(
        thread_id="trip-001",
        db_path=db_path
    )

    mock_agent["planner"].invoke.return_value = Plan(
        goal="Подорож до Парижа",
        steps=["Перевірити погоду в Парижі"]
    )

    start_session(
        query="Подорож до Парижа",
        thread_id="trip-002",
        db_path=db_path,
        save_log=False
    )

    first_after = inspect_session(
        thread_id="trip-001",
        db_path=db_path
    )

    second = inspect_session(
        thread_id="trip-002",
        db_path=db_path
    )

    # Перша сесія залишилася незмінною
    assert first_before == first_after

    assert first_after["thread_id"] != second["thread_id"]
    assert first_after["goal"] != second["goal"]
    assert first_after["plan"] != second["plan"]

    assert (
        first_after["checkpoint_id"]
        != second["checkpoint_id"]
    )

    assert first_after["completed"] is True
    assert second["completed"] is True


# ==========================================================
# UPDATE SESSION TESTS
# ==========================================================


def test_update_session(tmp_path, mock_agent):

    db_path = tmp_path / "test.db"

    original_query = (
        "Перевір погоду в Барселоні "
        "17 червня 2027 року"
    )

    updated_query = (
        "Зміни дату на 15 червня 2027 року"
    )

    mock_agent["planner"].invoke.return_value = Plan(
        goal="Погода в Барселоні 17 червня 2027 року",
        steps=["Отримати прогноз на 17 червня"]
    )

    original = start_session(
        query=original_query,
        thread_id="trip-001",
        db_path=db_path,
        save_log=False
    )

    before = inspect_session(
        thread_id="trip-001",
        db_path=db_path
    )

    mock_agent["planner"].invoke.return_value = Plan(
        goal="Погода в Барселоні 15 червня 2027 року",
        steps=["Отримати прогноз на 15 червня"]
    )

    updated = update_session(
        query=updated_query,
        thread_id="trip-001",
        db_path=db_path,
        save_log=False
    )

    after = inspect_session(
        thread_id="trip-001",
        db_path=db_path
    )

    # Сесія успішно завершена
    assert updated["completed"] is True
    assert updated["stop_reason"] is None

    # Ідентифікатор сесії не змінився
    assert before["thread_id"] == after["thread_id"]

    # Мета та план оновлені
    assert original["goal"] != updated["goal"]
    assert original["plan"] != updated["plan"]
    assert "15 червня" in updated["goal"]

    # Старі результати не використовуються
    assert updated["iteration_count"] == 1
    assert len(updated["results"]) == 1
    assert "15 червня" in updated["results"][0]["step"]

    # Створено новий checkpoint
    assert before["checkpoint_id"] != after["checkpoint_id"]

    # Planner запускався для обох запитів
    assert mock_agent["planner"].invoke.call_count == 2

    # Історія повідомлень збережена
    human_messages = [
        message.content
        for message in updated["messages"]
        if isinstance(message, HumanMessage)
    ]

    assert human_messages == [
        original_query,
        updated_query
    ]


def test_update_session_preserves_planner_context(
    tmp_path,
    mock_agent
):

    db_path = tmp_path / "test.db"

    original_query = "Сплануй подорож до Барселони"
    updated_query = "Зміни дату на 15 червня"

    start_session(
        query=original_query,
        thread_id="trip-001",
        db_path=db_path,
        save_log=False
    )

    update_session(
        query=updated_query,
        thread_id="trip-001",
        db_path=db_path,
        save_log=False
    )

    # Отримуємо повідомлення останнього виклику Planner
    messages = (
        mock_agent["planner"]
        .invoke.call_args.args[0]
    )

    human_messages = [
        message.content
        for message in messages
        if isinstance(message, HumanMessage)
    ]

    assert human_messages == [
        original_query,
        updated_query
    ]

    # Попередня відповідь асистента також доступна
    assert any(
        isinstance(message, AIMessage)
        for message in messages
    )


# ==========================================================
# BOOKING STATE PRESERVATION TESTS
# ==========================================================


def test_update_session_preserves_booking_state(
    tmp_path,
    mock_agent
):

    db_path = tmp_path / "test.db"

    start_session(
        query="Сплануй подорож до Барселони",
        thread_id="trip-001",
        db_path=db_path,
        save_log=False
    )

    config = create_thread_config("trip-001")

    # Імітуємо раніше підтверджене бронювання
    with create_checkpointer(db_path) as checkpointer:

        graph = pe.build_plan_execute_graph(
            checkpointer=checkpointer
        )

        graph.update_state(
            config,
            {"booking_completed": True},
            as_node="finalize"
        )

        snapshot = graph.get_state(config)

        assert snapshot.values["booking_completed"] is True
        assert not snapshot.next

    # Оновлюємо параметри подорожі
    updated = update_session(
        query="Зміни дату подорожі",
        thread_id="trip-001",
        db_path=db_path,
        save_log=False
    )

    assert updated["booking_completed"] is True
    assert updated["completed"] is True


# ==========================================================
# UPDATE SESSION ERROR TESTS
# ==========================================================


@pytest.mark.parametrize("query", ["", " ", "\n"])
def test_update_session_empty_query(tmp_path, query):

    with pytest.raises(
        ValueError,
        match="Запит не може бути порожнім"
    ):

        update_session(
            query=query,
            thread_id="trip-001",
            db_path=tmp_path / "test.db",
            save_log=False
        )


def test_update_session_not_found(tmp_path):

    with pytest.raises(
        ValueError,
        match="не знайдено"
    ):

        update_session(
            query="Зміни дату",
            thread_id="unknown-thread",
            db_path=tmp_path / "test.db",
            save_log=False
        )


def test_update_paused_session(tmp_path, mock_agent):

    db_path = tmp_path / "test.db"

    start_session(
        query="Сплануй подорож",
        thread_id="trip-001",
        db_path=db_path,
        interrupt_after=["executor"],
        save_log=False
    )

    with pytest.raises(
        ValueError,
        match="має незавершені кроки"
    ):

        update_session(
            query="Зміни дату",
            thread_id="trip-001",
            db_path=db_path,
            save_log=False
        )


def test_update_failed_session(tmp_path, mock_agent):

    db_path = tmp_path / "test.db"

    # Імітуємо помилку Planner
    mock_agent["planner"].invoke.side_effect = TimeoutError(
        "Request timed out"
    )

    result = start_session(
        query="Сплануй подорож",
        thread_id="trip-001",
        db_path=db_path,
        save_log=False
    )

    assert result["completed"] is False
    assert result["stop_reason"] == "TIMEOUT_EXCEEDED"

    with pytest.raises(
        ValueError,
        match="не завершена успішно"
    ):

        update_session(
            query="Зміни дату",
            thread_id="trip-001",
            db_path=db_path,
            save_log=False
        )