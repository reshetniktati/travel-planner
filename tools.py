import logging

from datetime import date as Date
from decimal import Decimal, ROUND_HALF_UP

from langchain_core.tools import tool

from data_loader import load_json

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
    BudgetItem,
    DistanceInput,
    BookingInput,
    BookingDates
)

from uuid import uuid4


logger = logging.getLogger(__name__)

CITY_ALIASES = {
    "барселона": "barcelona",
    "барселони": "barcelona",
    "барселоні": "barcelona",
    "мадрид": "madrid",
    "мадрида": "madrid",
    "мадриді": "madrid",
    "париж": "paris",
    "парижа": "paris",
    "парижі": "paris",
    "рим": "rome",
    "риму": "rome",
    "римі": "rome",
    "стамбул": "istanbul",
    "стамбула": "istanbul",
    "стамбулі": "istanbul",
    "i̇stanbul": "istanbul"
}


def normalize_city(city: str) -> str:
    """Перетворює назву міста на ключ mock-бази."""

    normalized = city.strip().casefold()

    return CITY_ALIASES.get(
        normalized,
        normalized
    )

def round_money(value: Decimal) -> float:
    """Округлює грошову суму до двох знаків."""

    return float(
        value.quantize(
            Decimal("0.01"),
            rounding=ROUND_HALF_UP
        )
    )

def handle_tool_error(error: Exception) -> str:
    """Перетворює помилку на стандартну JSON-відповідь."""

    if isinstance(error, ToolError):
        return error_response(
            error.code,
            error.message
        )

    logger.error(
        "Unexpected tool execution error",
        exc_info=(
            type(error),
            error,
            error.__traceback__
        )
    )

    return error_response(
        ErrorCode.INTERNAL_ERROR,
        "Внутрішня помилка виконання інструмента"
    )


@tool(args_schema=WeatherInput)
def weather_lookup(
    city: str,
    date: Date
) -> str:
    """
    Отримує симульований прогноз погоди для міста
    на конкретну дату.

    Використовуй цей інструмент для планування
    подорожей, вибору активностей та адаптації
    маршруту до погодних умов.

    Для прогнозу на декілька днів викликай
    інструмент окремо для кожної дати.

    Приклад:
        city="Barcelona", date="2027-06-15"

    Повертає температуру, погодні умови,
    вологість та ймовірність опадів.

    Дані є навчальними, а не реальним прогнозом.
    """

    try:
        weather_data = load_json("weather.json")

        city_key = normalize_city(city)

        if city_key not in weather_data:
            raise ToolError(
                ErrorCode.CITY_NOT_FOUND,
                f"Місто '{city}' не знайдено"
            )

        date_key = date.isoformat()

        city_weather = weather_data[city_key]

        if date_key not in city_weather:
            raise ToolError(
                ErrorCode.WEATHER_NOT_FOUND,
                f"Прогноз для {city_key} "
                f"на {date_key} відсутній"
            )

        forecast = city_weather[date_key]

        return success_response({
            "city": city_key,
            "date": date_key,
            **forecast,
            "source": "mock_weather",
            "simulated": True
        })

    except Exception as error:
        return handle_tool_error(error)


@tool(args_schema=CurrencyInput)
def currency_converter(
    amount: float,
    from_currency: str,
    to_currency: str
) -> str:
    """
    Конвертує грошову суму з однієї валюти в іншу.

    Використовуй для розрахунку бюджету подорожі,
    конвертації вартості проживання, харчування,
    транспорту та туристичних пам'яток.

    Підтримувані валюти:
        USD, EUR, UAH, GBP, TRY, PLN, CHF, JPY.

    Приклад:
        amount=500,
        from_currency="EUR",
        to_currency="UAH"

    Повертає конвертовану суму та курс обміну.

    Курси валют є симульованими, а не актуальними.
    """

    try:
        currency_data = load_json("currencies.json")

        rates = currency_data["rates"]

        from_currency = from_currency.upper()
        to_currency = to_currency.upper()

        if from_currency not in rates:
            raise ToolError(
                ErrorCode.CURRENCY_NOT_SUPPORTED,
                f"Валюта '{from_currency}' не підтримується"
            )

        if to_currency not in rates:
            raise ToolError(
                ErrorCode.CURRENCY_NOT_SUPPORTED,
                f"Валюта '{to_currency}' не підтримується"
            )

        decimal_amount = Decimal(str(amount))

        from_rate = Decimal(
            str(rates[from_currency])
        )

        to_rate = Decimal(
            str(rates[to_currency])
        )

        exchange_rate = to_rate / from_rate

        converted_amount = (
            decimal_amount * to_rate / from_rate
        )

        return success_response({
            "amount": amount,
            "from_currency": from_currency,
            "to_currency": to_currency,
            "converted_amount": round_money(
                converted_amount
            ),
            "exchange_rate": float(
                round(exchange_rate, 6)
            ),
            "source": "mock_exchange_rates",
            "simulated": True
        })

    except Exception as error:
        return handle_tool_error(error)


@tool(args_schema=AttractionInput)
def attraction_search(
    city: str,
    category: str = "all"
) -> str:
    """
    Знаходить туристичні пам'ятки у вибраному місті.

    Використовуй для планування туристичного маршруту,
    пошуку цікавих місць та розрахунку вартості
    відвідування пам'яток.

    Доступні категорії:
        all, architecture, museum, nature,
        history, entertainment.

    Використовуй category="all", щоб отримати
    всі доступні пам'ятки міста.

    Приклади:
        city="Barcelona", category="all"
        city="Barcelona", category="museum"

    Повертає назви пам'яток, категорії, ціни
    для однієї особи, валюту, тривалість
    відвідування та ознаку indoor.

    Для дощової погоди віддавай перевагу
    пам'яткам з indoor=True.

    Дані та ціни є навчальними.
    """

    try:
        attractions_data = load_json(
            "attractions.json"
        )

        city_key = normalize_city(city)

        if city_key not in attractions_data:
            raise ToolError(
                ErrorCode.CITY_NOT_FOUND,
                f"Місто '{city}' не знайдено"
            )

        attractions = attractions_data[city_key]

        if category != "all":
            attractions = [
                attraction
                for attraction in attractions
                if attraction["category"] == category
            ]

        if not attractions:
            raise ToolError(
                ErrorCode.ATTRACTIONS_NOT_FOUND,
                f"Пам'ятки категорії '{category}' "
                f"у місті '{city_key}' не знайдено"
            )

        return success_response({
            "city": city_key,
            "category": category,
            "count": len(attractions),
            "attractions": attractions,
            "price_per_person": True,
            "source": "mock_attractions",
            "simulated": True
        })

    except Exception as error:
        return handle_tool_error(error)

@tool(args_schema=BudgetInput)
def budget_calculator(
    items: list[BudgetItem]
) -> str:
    """
    Розраховує загальний бюджет подорожі
    на основі списку витрат.

    Використовуй для підсумовування вартості
    проживання, харчування, транспорту,
    квитків та інших витрат.

    Усі суми повинні бути в одній валюті.
    Якщо валюти відрізняються, спочатку
    використовуй currency_converter.

    Враховуй кількість туристів, днів
    та ночей перед передачею сум.

    Приклад:
        items=[
            {"name": "Hotel", "cost": 6000},
            {"name": "Food", "cost": 3000}
        ]

    Повертає деталізацію витрат,
    кількість статей та загальну суму.
    """

    try:
        total = Decimal("0")

        breakdown = []

        for item in items:
            cost = Decimal(str(item.cost))

            total += cost

            breakdown.append({
                "name": item.name,
                "cost": item.cost
            })

        return success_response({
            "items": breakdown,
            "items_count": len(breakdown),
            "total_cost": round_money(total),
            "source": "budget_calculation"
        })

    except Exception as error:
        return handle_tool_error(error)


@tool(args_schema=DistanceInput)
def distance_calculator(
    origin: str,
    destination: str
) -> str:
    """
    Визначає приблизну відстань між двома містами.

    Використовуй для планування міжміських
    подорожей, оцінки відстані та вибору
    способу пересування.

    Підтримує маршрути в обох напрямках.

    Приклади:
        origin="Barcelona", destination="Madrid"
        origin="Madrid", destination="Barcelona"

    Повертає автомобільну відстань та
    відстань по прямій у кілометрах.

    Не використовуй для розрахунку відстаней
    між пам'ятками всередині міста.

    Дані є симульованими.
    """

    try:
        distances = load_json("distances.json")

        origin_key = normalize_city(origin)
        destination_key = normalize_city(destination)

        if origin_key == destination_key:
            raise ToolError(
                ErrorCode.VALIDATION_ERROR,
                "Міста відправлення та призначення "
                "повинні відрізнятися"
            )

        known_cities = {
            city
            for route in distances
            for city in (
                route["origin"],
                route["destination"]
            )
        }

        for city in (origin_key, destination_key):

            if city not in known_cities:
                raise ToolError(
                    ErrorCode.CITY_NOT_FOUND,
                    f"Місто '{city}' не знайдено"
                )

        for route in distances:
            direct_match = (
                route["origin"] == origin_key
                and route["destination"] == destination_key
            )

            reverse_match = (
                route["origin"] == destination_key
                and route["destination"] == origin_key
            )

            if direct_match or reverse_match:
                return success_response({
                    "origin": origin_key,
                    "destination": destination_key,
                    "road_distance_km": route[
                        "road_distance_km"
                    ],
                    "air_distance_km": route[
                        "air_distance_km"
                    ],
                    "source": "mock_distances",
                    "simulated": True
                })

        raise ToolError(
            ErrorCode.DISTANCE_NOT_FOUND,
            f"Маршрут між '{origin_key}' "
            f"та '{destination_key}' не знайдено"
        )

    except Exception as error:
        return handle_tool_error(error)


@tool(args_schema=BookingInput)
def booking_confirm(
    hotel: str,
    dates: BookingDates,
    total_cost: float
) -> str:
    """
    Симулює підтвердження бронювання готелю.

    Використовуй лише тоді, коли користувач
    явно просить забронювати готель.

    Не використовуй для пошуку готелів,
    порівняння цін або планування бюджету.

    Інструмент є ризикованою операцією
    та повинен виконуватися лише після
    підтвердження користувачем через HITL.

    Приклад:
        hotel="Barcelona Central Hotel"
        dates={
            "check_in": "2027-06-15",
            "check_out": "2027-06-18"
        }
        total_cost=12000

    total_cost — загальна вартість
    бронювання у гривнях (UAH).

    Повертає ідентифікатор бронювання,
    назву готелю, дати, кількість ночей
    та загальну вартість.

    Реальне бронювання та списання
    коштів не здійснюються.
    """

    try:
        nights = (
            dates.check_out - dates.check_in
        ).days

        booking_id = str(uuid4())

        return success_response({
            "booking_id": booking_id,
            "booking_status": "confirmed",
            "hotel": hotel,
            "check_in": dates.check_in.isoformat(),
            "check_out": dates.check_out.isoformat(),
            "nights": nights,
            "total_cost": round_money(
                Decimal(str(total_cost))
            ),
            "currency": "UAH",
            "source": "mock_booking",
            "simulated": True
        })

    except Exception as error:
        return handle_tool_error(error)


DOMAIN_TOOLS = [
    weather_lookup,
    currency_converter,
    attraction_search,
    budget_calculator,
    distance_calculator
]


DOMAIN_TOOL_MAP = {
    tool_instance.name: tool_instance
    for tool_instance in DOMAIN_TOOLS
}

RISKY_TOOLS = [
    booking_confirm
]


RISKY_TOOL_MAP = {
    tool_instance.name: tool_instance
    for tool_instance in RISKY_TOOLS
}


RISKY_TOOL_NAMES = frozenset(
    RISKY_TOOL_MAP.keys()
)