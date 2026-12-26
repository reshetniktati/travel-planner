import pytest

from datetime import date
from pydantic import ValidationError, TypeAdapter

from errors import ErrorCode, ToolError

from responses import (
    success_response,
    error_response
)

from schemas import (
    WeatherInput,
    CurrencyInput,
    AttractionInput,
    BudgetInput,
    DistanceInput,
    BookingInput,
    KnowledgeInput,
    Plan,
    ReplanDecision,
    ToolResponse
)

# Тестування параметрів прогнозу погоди

def test_weather_valid_input():
    result = WeatherInput(
        city=" Barcelona ",
        date="2027-06-15"
    )

    assert result.city == "barcelona"
    assert result.date == date(2027, 6, 15)


@pytest.mark.parametrize(
    "invalid_date",
    [
        "2027-02-30",
        "tomorrow",
        "invalid"
    ]
)
def test_weather_invalid_date(invalid_date):

    with pytest.raises(ValidationError):
        WeatherInput(
            city="Barcelona",
            date=invalid_date
        )


def test_weather_empty_city():

    with pytest.raises(ValidationError):
        WeatherInput(
            city=" ",
            date="2027-06-15"
        )


def test_weather_extra_field():

    with pytest.raises(ValidationError):
        WeatherInput(
            city="Barcelona",
            date="2027-06-15",
            unknown_field=True
        )


# Тестування параметрів конвертації валют

def test_currency_valid_input():
    result = CurrencyInput(
        amount=500,
        from_currency="eur",
        to_currency="uah"
    )

    assert result.amount == 500
    assert result.from_currency == "EUR"
    assert result.to_currency == "UAH"


@pytest.mark.parametrize(
    "invalid_amount",
    [
        0,
        -100,
        float("inf"),
        float("nan")
    ]
)
def test_currency_invalid_amount(invalid_amount):

    with pytest.raises(ValidationError):
        CurrencyInput(
            amount=invalid_amount,
            from_currency="EUR",
            to_currency="UAH"
        )


@pytest.mark.parametrize(
    "invalid_currency",
    [
        "EU",
        "EURO",
        "123",
        "E1R",
        "ЄВР"
    ]
)
def test_currency_invalid_code(invalid_currency):

    with pytest.raises(ValidationError):
        CurrencyInput(
            amount=100,
            from_currency=invalid_currency,
            to_currency="UAH"
        )



# Тестування пошуку туристичних пам'яток

def test_attraction_valid_input():
    result = AttractionInput(
        city=" Barcelona ",
        category=" MUSEUM "
    )

    assert result.city == "barcelona"
    assert result.category == "museum"


def test_attraction_default_category():
    result = AttractionInput(
        city="Barcelona"
    )

    assert result.category == "all"


def test_attraction_invalid_category():

    with pytest.raises(ValidationError):
        AttractionInput(
            city="Barcelona",
            category="unknown"
        )


# Тестування параметрів розрахунку бюджету

def test_budget_valid_items():
    result = BudgetInput(
        items=[
            {"name": "Hotel", "cost": 6000},
            {"name": "Food", "cost": 3000}
        ]
    )

    assert len(result.items) == 2
    assert result.items[0].name == "Hotel"
    assert result.items[0].cost == 6000


def test_budget_zero_cost():
    result = BudgetInput(
        items=[
            {"name": "Park", "cost": 0}
        ]
    )

    assert result.items[0].cost == 0


def test_budget_empty_items():

    with pytest.raises(ValidationError):
        BudgetInput(items=[])


def test_budget_negative_cost():

    with pytest.raises(ValidationError):
        BudgetInput(
            items=[
                {"name": "Hotel", "cost": -500}
            ]
        )


def test_budget_duplicate_items():

    with pytest.raises(ValidationError):
        BudgetInput(
            items=[
                {"name": "Hotel", "cost": 500},
                {"name": " hotel ", "cost": 700}
            ]
        )


def test_budget_empty_item_name():

    with pytest.raises(ValidationError):
        BudgetInput(
            items=[
                {"name": " ", "cost": 500}
            ]
        )


# Тестування параметрів маршруту

def test_distance_valid_input():
    result = DistanceInput(
        origin=" Barcelona ",
        destination="MADRID"
    )

    assert result.origin == "barcelona"
    assert result.destination == "madrid"


def test_distance_same_city():

    with pytest.raises(ValidationError):
        DistanceInput(
            origin="Barcelona",
            destination=" BARCELONA "
        )


def test_distance_empty_destination():

    with pytest.raises(ValidationError):
        DistanceInput(
            origin="Barcelona",
            destination=""
        )


# Тестування параметрів ризикованого інструмента

def test_booking_valid_input():
    result = BookingInput(
        hotel="Barcelona Central Hotel",
        dates={
            "check_in": "2027-06-15",
            "check_out": "2027-06-18"
        },
        total_cost=12000
    )

    assert result.hotel == "Barcelona Central Hotel"
    assert result.dates.check_in == date(2027, 6, 15)
    assert result.dates.check_out == date(2027, 6, 18)
    assert result.total_cost == 12000


@pytest.mark.parametrize(
    "check_out",
    [
        "2027-06-14",
        "2027-06-15"
    ]
)
def test_booking_invalid_date_range(check_out):

    with pytest.raises(ValidationError):
        BookingInput(
            hotel="Barcelona Central Hotel",
            dates={
                "check_in": "2027-06-15",
                "check_out": check_out
            },
            total_cost=12000
        )


@pytest.mark.parametrize(
    "invalid_cost",
    [0, -500]
)
def test_booking_invalid_cost(invalid_cost):

    with pytest.raises(ValidationError):
        BookingInput(
            hotel="Barcelona Central Hotel",
            dates={
                "check_in": "2027-06-15",
                "check_out": "2027-06-18"
            },
            total_cost=invalid_cost
        )


def test_booking_invalid_hotel():

    with pytest.raises(ValidationError):
        BookingInput(
            hotel="12345",
            dates={
                "check_in": "2027-06-15",
                "check_out": "2027-06-18"
            },
            total_cost=12000
        )


# Тестування параметрів Agentic RAG

def test_knowledge_valid_query():
    result = KnowledgeInput(
        query="  Транспорт у Барселоні  "
    )

    assert result.query == "Транспорт у Барселоні"


@pytest.mark.parametrize(
    "invalid_query",
    [
        "",
        "ab",
        "!!!",
        " " * 10,
        "a" * 501
    ]
)
def test_knowledge_invalid_query(invalid_query):

    with pytest.raises(ValidationError):
        KnowledgeInput(
            query=invalid_query
        )


# Тестування структурованого плану

def test_plan_valid_input():
    result = Plan(
        goal="  Подорож до Барселони  ",
        steps=[
            "  Отримати прогноз погоди  ",
            "Розрахувати бюджет"
        ]
    )

    assert result.goal == "Подорож до Барселони"

    assert result.steps == [
        "Отримати прогноз погоди",
        "Розрахувати бюджет"
    ]


def test_plan_empty_goal():

    with pytest.raises(ValidationError):
        Plan(
            goal=" ",
            steps=["Знайти пам'ятки"]
        )


@pytest.mark.parametrize(
    "invalid_steps",
    [
        [],
        [" "],
        ["Знайти готель", " знайти готель "],
        [f"Step {i}" for i in range(11)]
    ]
)
def test_plan_invalid_steps(invalid_steps):

    with pytest.raises(ValidationError):
        Plan(
            goal="Подорож до Барселони",
            steps=invalid_steps
        )


# Тестування рішень Replanner

@pytest.mark.parametrize(
    "action",
    ["continue", "finish"]
)
def test_replan_valid_action(action):
    result = ReplanDecision(
        action=action,
        reasoning="Достатньо інформації"
    )

    assert result.action == action
    assert result.updated_steps is None


def test_replan_valid_updated_steps():
    result = ReplanDecision(
        action="replan",
        updated_steps=[
            " Знайти музеї ",
            "Оновити маршрут"
        ],
        reasoning="Очікується дощ"
    )

    assert result.updated_steps == [
        "Знайти музеї",
        "Оновити маршрут"
    ]


@pytest.mark.parametrize(
    "invalid_steps",
    [
        None,
        [],
        [" "],
        ["Знайти музеї", "знайти музеї"]
    ]
)
def test_replan_invalid_updated_steps(invalid_steps):

    with pytest.raises(ValidationError):
        ReplanDecision(
            action="replan",
            updated_steps=invalid_steps,
            reasoning="Необхідно оновити план"
        )


@pytest.mark.parametrize(
    "action",
    ["continue", "finish"]
)
def test_replan_unexpected_updated_steps(action):

    with pytest.raises(ValidationError):
        ReplanDecision(
            action=action,
            updated_steps=["Новий крок"],
            reasoning="Поточний крок завершено"
        )


def test_replan_invalid_action():

    with pytest.raises(ValidationError):
        ReplanDecision(
            action="unknown",
            reasoning="Невідома дія"
        )


# Тестування стандартизованих JSON-відповідей

def test_success_response():
    response = success_response({
        "city": "Barcelona",
        "temperature": 24
    })

    assert isinstance(response, str)

    result = TypeAdapter(
        ToolResponse
    ).validate_json(response)

    assert result.status == "success"
    assert result.data["city"] == "Barcelona"
    assert result.data["temperature"] == 24


def test_error_response():
    response = error_response(
        ErrorCode.CITY_NOT_FOUND,
        "Місто не знайдено"
    )

    assert isinstance(response, str)

    result = TypeAdapter(
        ToolResponse
    ).validate_json(response)

    assert result.status == "error"
    assert result.error.code == ErrorCode.CITY_NOT_FOUND
    assert result.error.message == "Місто не знайдено"


def test_invalid_response_status():

    with pytest.raises(ValidationError):
        TypeAdapter(ToolResponse).validate_python({
            "status": "unknown",
            "data": {}
        })


def test_success_response_missing_data():

    with pytest.raises(ValidationError):
        TypeAdapter(ToolResponse).validate_python({
            "status": "success"
        })


def test_error_response_missing_error():

    with pytest.raises(ValidationError):
        TypeAdapter(ToolResponse).validate_python({
            "status": "error"
        })


def test_tool_error():
    error = ToolError(
        code=ErrorCode.CITY_NOT_FOUND,
        message="Місто не знайдено"
    )

    assert isinstance(error, Exception)
    assert error.code == ErrorCode.CITY_NOT_FOUND
    assert error.message == "Місто не знайдено"
    assert str(error) == "Місто не знайдено"