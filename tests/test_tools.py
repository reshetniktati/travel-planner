import json

import pytest

from pydantic import ValidationError, TypeAdapter

from data_loader import load_json

from schemas import ToolResponse

from tools import (
    normalize_city,
    weather_lookup,
    currency_converter,
    attraction_search,
    budget_calculator,
    distance_calculator,
    DOMAIN_TOOLS,
    DOMAIN_TOOL_MAP
)


def invoke_tool(tool_instance, args: dict) -> dict:
    """Виконує інструмент та перевіряє контракт відповіді."""

    result = tool_instance.invoke(args)

    assert isinstance(result, str)

    TypeAdapter(ToolResponse).validate_json(result)

    return json.loads(result)


# ==================================================
# WEATHER LOOKUP
# ==================================================


@pytest.mark.parametrize(
    "city,date,temperature,condition",
    [
        ("Barcelona", "2027-06-15", 26, "sunny"),
        ("Barcelona", "2027-06-16", 24, "partly_cloudy"),
        ("Барселона", "2027-06-17", 22, "rainy"),
        ("Madrid", "2027-06-15", 30, "sunny"),
        ("Paris", "2027-06-15", 21, "cloudy"),
        ("Rome", "2027-06-15", 28, "sunny"),
        ("Istanbul", "2027-06-15", 25, "partly_cloudy")
    ]
)
def test_weather_success(
    city,
    date,
    temperature,
    condition
):
    result = invoke_tool(
        weather_lookup,
        {
            "city": city,
            "date": date
        }
    )

    assert result["status"] == "success"

    data = result["data"]

    assert data["temperature_c"] == temperature
    assert data["condition"] == condition
    assert data["date"] == date
    assert data["simulated"] is True
    assert data["source"] == "mock_weather"


def test_weather_unknown_city():
    result = invoke_tool(
        weather_lookup,
        {
            "city": "Unknown City",
            "date": "2027-06-15"
        }
    )

    assert result["status"] == "error"
    assert result["error"]["code"] == "CITY_NOT_FOUND"


def test_weather_unknown_date():
    result = invoke_tool(
        weather_lookup,
        {
            "city": "Barcelona",
            "date": "2027-12-25"
        }
    )

    assert result["status"] == "error"
    assert result["error"]["code"] == "WEATHER_NOT_FOUND"


def test_weather_invalid_date():
    with pytest.raises(ValidationError):
        weather_lookup.invoke({
            "city": "Barcelona",
            "date": "invalid-date"
        })

# ==================================================
# CURRENCY CONVERTER
# ==================================================


@pytest.mark.parametrize(
    "amount,from_currency,to_currency,expected",
    [
        (500, "EUR", "UAH", 22826.09),
        (100, "USD", "EUR", 92.0),
        (1000, "UAH", "EUR", 21.90),
        (100, "EUR", "EUR", 100.0),
        (100, "usd", "uah", 4200.0),
        (100, "USD", "JPY", 15000.0)
    ]
)
def test_currency_success(
    amount,
    from_currency,
    to_currency,
    expected
):
    result = invoke_tool(
        currency_converter,
        {
            "amount": amount,
            "from_currency": from_currency,
            "to_currency": to_currency
        }
    )

    assert result["status"] == "success"

    data = result["data"]

    assert data["converted_amount"] == expected
    assert data["from_currency"] == from_currency.upper()
    assert data["to_currency"] == to_currency.upper()
    assert data["exchange_rate"] > 0
    assert data["simulated"] is True
    assert data["source"] == "mock_exchange_rates"


@pytest.mark.parametrize(
    "from_currency,to_currency",
    [
        ("CAD", "UAH"),
        ("EUR", "AUD")
    ]
)
def test_currency_not_supported(
    from_currency,
    to_currency
):
    result = invoke_tool(
        currency_converter,
        {
            "amount": 100,
            "from_currency": from_currency,
            "to_currency": to_currency
        }
    )

    assert result["status"] == "error"

    assert (
        result["error"]["code"]
        == "CURRENCY_NOT_SUPPORTED"
    )


@pytest.mark.parametrize("amount", [0, -100])
def test_currency_invalid_amount(amount):
    with pytest.raises(ValidationError):
        currency_converter.invoke({
            "amount": amount,
            "from_currency": "EUR",
            "to_currency": "UAH"
        })


def test_currency_invalid_code():
    with pytest.raises(ValidationError):
        currency_converter.invoke({
            "amount": 100,
            "from_currency": "EURO",
            "to_currency": "UAH"
        })


# ==================================================
# ATTRACTION SEARCH
# ==================================================


@pytest.mark.parametrize(
    "city,category,expected_count",
    [
        ("Barcelona", "all", 8),
        ("Barcelona", "museum", 2),
        ("Barcelona", "architecture", 2),
        ("Барселона", "NATURE", 2),
        ("Barcelona", "history", 1),
        ("Barcelona", "entertainment", 1),
        ("Paris", "all", 2)
    ]
)
def test_attraction_success(
    city,
    category,
    expected_count
):
    result = invoke_tool(
        attraction_search,
        {
            "city": city,
            "category": category
        }
    )

    assert result["status"] == "success"

    data = result["data"]

    assert data["count"] == expected_count
    assert len(data["attractions"]) == expected_count
    assert data["price_per_person"] is True
    assert data["simulated"] is True

    if category.casefold() != "all":
        assert all(
            item["category"] == category.casefold()
            for item in data["attractions"]
        )


def test_attraction_default_category():
    result = invoke_tool(
        attraction_search,
        {"city": "Barcelona"}
    )

    assert result["status"] == "success"
    assert result["data"]["category"] == "all"
    assert result["data"]["count"] == 8


def test_attraction_unknown_city():
    result = invoke_tool(
        attraction_search,
        {
            "city": "Unknown City",
            "category": "all"
        }
    )

    assert result["status"] == "error"
    assert result["error"]["code"] == "CITY_NOT_FOUND"


def test_attraction_empty_category_results():
    result = invoke_tool(
        attraction_search,
        {
            "city": "Paris",
            "category": "nature"
        }
    )

    assert result["status"] == "error"

    assert (
        result["error"]["code"]
        == "ATTRACTIONS_NOT_FOUND"
    )


def test_attraction_invalid_category():
    with pytest.raises(ValidationError):
        attraction_search.invoke({
            "city": "Barcelona",
            "category": "unknown"
        })


def test_attraction_filter_does_not_mutate_cache():
    invoke_tool(
        attraction_search,
        {
            "city": "Barcelona",
            "category": "museum"
        }
    )

    result = invoke_tool(
        attraction_search,
        {
            "city": "Barcelona",
            "category": "all"
        }
    )

    assert result["data"]["count"] == 8


# ==================================================
# BUDGET CALCULATOR
# ==================================================


@pytest.mark.parametrize(
    "items,expected_total",
    [
        (
            [
                {"name": "Hotel", "cost": 6000},
                {"name": "Food", "cost": 3000}
            ],
            9000.0
        ),
        (
            [
                {"name": "Hotel", "cost": 200},
                {"name": "Food", "cost": 240},
                {"name": "Transport", "cost": 60},
                {"name": "Attractions", "cost": 186}
            ],
            686.0
        ),
        (
            [
                {"name": "Park", "cost": 0}
            ],
            0.0
        ),
        (
            [
                {"name": "A", "cost": 0.1},
                {"name": "B", "cost": 0.2}
            ],
            0.3
        ),
        (
            [
                {"name": "Ticket", "cost": 10.125}
            ],
            10.13
        )
    ]
)
def test_budget_success(items, expected_total):
    result = invoke_tool(
        budget_calculator,
        {"items": items}
    )

    assert result["status"] == "success"

    data = result["data"]

    assert data["total_cost"] == expected_total
    assert data["items_count"] == len(items)
    assert data["items"] == items
    assert data["source"] == "budget_calculation"


@pytest.mark.parametrize(
    "items",
    [
        [],
        [{"name": "Hotel", "cost": -100}],
        [
            {"name": "Hotel", "cost": 100},
            {"name": " hotel ", "cost": 200}
        ],
        [{"name": "", "cost": 100}],
        [{"name": "Hotel"}],
        [
            {
                "name": "Hotel",
                "cost": 100,
                "currency": "EUR"
            }
        ]
    ]
)
def test_budget_invalid_items(items):
    with pytest.raises(ValidationError):
        budget_calculator.invoke({
            "items": items
        })

# ==================================================
# DISTANCE CALCULATOR
# ==================================================


@pytest.mark.parametrize(
    "origin,destination,road_distance,air_distance",
    [
        ("Barcelona", "Madrid", 620, 505),
        ("Madrid", "Barcelona", 620, 505),
        ("Барселона", "Париж", 1035, 830),
        ("Paris", "Rome", 1420, 1105),
        ("Rome", "Istanbul", 2250, 1375)
    ]
)
def test_distance_success(
    origin,
    destination,
    road_distance,
    air_distance
):
    result = invoke_tool(
        distance_calculator,
        {
            "origin": origin,
            "destination": destination
        }
    )

    assert result["status"] == "success"

    data = result["data"]

    assert data["road_distance_km"] == road_distance
    assert data["air_distance_km"] == air_distance
    assert data["origin"] == normalize_city(origin)
    assert data["destination"] == normalize_city(destination)
    assert data["simulated"] is True
    assert data["source"] == "mock_distances"


@pytest.mark.parametrize(
    "origin,destination,error_code",
    [
        (
            "Barcelona",
            "Unknown City",
            "CITY_NOT_FOUND"
        ),
        (
            "Unknown City",
            "Barcelona",
            "CITY_NOT_FOUND"
        ),
        (
            "Madrid",
            "Rome",
            "DISTANCE_NOT_FOUND"
        ),
        (
            "Barcelona",
            "Барселона",
            "VALIDATION_ERROR"
        )
    ]
)
def test_distance_domain_errors(
    origin,
    destination,
    error_code
):
    result = invoke_tool(
        distance_calculator,
        {
            "origin": origin,
            "destination": destination
        }
    )

    assert result["status"] == "error"
    assert result["error"]["code"] == error_code


@pytest.mark.parametrize(
    "origin,destination",
    [
        ("Barcelona", "Barcelona"),
        ("Barcelona", " BARCELONA "),
        ("", "Madrid"),
        ("Barcelona", "")
    ]
)
def test_distance_invalid_input(origin, destination):
    with pytest.raises(ValidationError):
        distance_calculator.invoke({
            "origin": origin,
            "destination": destination
        })


# ==================================================
# SYSTEM ERROR HANDLING
# ==================================================


@pytest.mark.parametrize(
    "tool_instance,args",
    [
        (
            weather_lookup,
            {
                "city": "Barcelona",
                "date": "2027-06-15"
            }
        ),
        (
            currency_converter,
            {
                "amount": 100,
                "from_currency": "EUR",
                "to_currency": "UAH"
            }
        ),
        (
            attraction_search,
            {
                "city": "Barcelona",
                "category": "all"
            }
        ),
        (
            distance_calculator,
            {
                "origin": "Barcelona",
                "destination": "Madrid"
            }
        )
    ]
)
def test_tool_data_loading_failure(
    monkeypatch,
    tool_instance,
    args
):
    def broken_loader(filename):
        raise FileNotFoundError("Mock file not found")

    monkeypatch.setattr(
        "tools.load_json",
        broken_loader
    )

    result = invoke_tool(tool_instance, args)

    assert result["status"] == "error"
    assert result["error"]["code"] == "INTERNAL_ERROR"

    assert "Mock file not found" not in result["error"]["message"]


def test_budget_internal_error(monkeypatch):
    def broken_round_money(value):
        raise RuntimeError("Calculation failed")

    monkeypatch.setattr(
        "tools.round_money",
        broken_round_money
    )

    result = invoke_tool(
        budget_calculator,
        {
            "items": [
                {"name": "Hotel", "cost": 100}
            ]
        }
    )

    assert result["status"] == "error"
    assert result["error"]["code"] == "INTERNAL_ERROR"


# ==================================================
# DATA LOADER
# ==================================================


@pytest.mark.parametrize(
    "filename,expected_type",
    [
        ("weather.json", dict),
        ("currencies.json", dict),
        ("attractions.json", dict),
        ("distances.json", list)
    ]
)
def test_load_json(filename, expected_type):
    result = load_json(filename)

    assert isinstance(result, expected_type)
    assert result


def test_load_json_cache():
    load_json.cache_clear()

    try:
        first = load_json("weather.json")
        second = load_json("weather.json")

        cache_info = load_json.cache_info()

        assert first is second
        assert cache_info.hits == 1
        assert cache_info.misses == 1
        assert cache_info.currsize == 1

    finally:
        load_json.cache_clear()


def test_load_json_missing_file():
    with pytest.raises(FileNotFoundError):
        load_json("nonexistent_file.json")


# ==================================================
# CITY NORMALIZATION
# ==================================================


@pytest.mark.parametrize(
    "city,expected",
    [
        ("Barcelona", "barcelona"),
        (" Барселона ", "barcelona"),
        ("Барселони", "barcelona"),
        ("Мадрид", "madrid"),
        ("Париж", "paris"),
        ("Рим", "rome"),
        ("Стамбул", "istanbul"),
        ("İstanbul", "istanbul"),
        ("Unknown City", "unknown city")
    ]
)
def test_normalize_city(city, expected):
    assert normalize_city(city) == expected


# ==================================================
# DOMAIN TOOLS REGISTRY
# ==================================================


def test_domain_tools_count():
    assert len(DOMAIN_TOOLS) == 5
    assert len(DOMAIN_TOOL_MAP) == 5


def test_domain_tools_names():
    expected_names = {
        "weather_lookup",
        "currency_converter",
        "attraction_search",
        "budget_calculator",
        "distance_calculator"
    }

    assert set(DOMAIN_TOOL_MAP) == expected_names


@pytest.mark.parametrize(
    "tool_instance",
    DOMAIN_TOOLS
)
def test_domain_tool_metadata(tool_instance):
    assert tool_instance.name
    assert tool_instance.description
    assert tool_instance.args_schema is not None

    assert (
        DOMAIN_TOOL_MAP[tool_instance.name]
        is tool_instance
    )

    schema = (
        tool_instance.args_schema.model_json_schema()
    )

    assert schema["type"] == "object"
    assert schema["properties"]