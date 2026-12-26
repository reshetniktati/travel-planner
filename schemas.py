from typing import (
    Any,
    Literal,
    Annotated,
    TypedDict
)

from pydantic import (
    BaseModel,
    Field,
    ConfigDict,
    field_validator,
    model_validator
)

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

from errors import ErrorCode
from datetime import date as Date


class ToolErrorDetail(BaseModel):
    """Детальна інформація про помилку."""

    code: ErrorCode = Field(
        description="Стандартизований код помилки"
    )

    message: str = Field(
        min_length=1,
        description="Опис причини помилки"
    )


class ToolSuccess(BaseModel):
    """Успішний результат виконання інструмента."""

    status: Literal["success"] = "success"

    data: dict[str, Any] = Field(
        description="Результат виконання інструмента"
    )


class ToolFailure(BaseModel):
    """Неуспішний результат виконання інструмента."""

    status: Literal["error"] = "error"

    error: ToolErrorDetail = Field(
        description="Інформація про помилку"
    )


ToolResponse = Annotated[
    ToolSuccess | ToolFailure,
    Field(discriminator="status")
]

class BaseToolInput(BaseModel):
    """Базова конфігурація параметрів інструментів."""

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
        allow_inf_nan=False
    )


class WeatherInput(BaseToolInput):
    """Параметри пошуку прогнозу погоди."""

    city: str = Field(
        min_length=2,
        max_length=100,
        description="Назва міста призначення"
    )

    date: Date = Field(
        description="Дата прогнозу у форматі YYYY-MM-DD"
    )

    @field_validator("city")
    @classmethod
    def normalize_city(cls, value: str) -> str:

        return value.casefold()


class CurrencyInput(BaseToolInput):
    """Параметри конвертації валют."""

    amount: float = Field(
        gt=0,
        description="Сума для конвертації"
    )

    from_currency: str = Field(
        min_length=3,
        max_length=3,
        description="Код початкової валюти, наприклад EUR"
    )

    to_currency: str = Field(
        min_length=3,
        max_length=3,
        description="Код цільової валюти, наприклад UAH"
    )

    @field_validator("from_currency", "to_currency")
    @classmethod
    def normalize_currency(cls, value: str) -> str:

        value = value.upper()

        if not value.isascii() or not value.isalpha():
            raise ValueError(
                "Код валюти повинен містити три латинські літери"
            )

        return value


class AttractionInput(BaseToolInput):
    """Параметри пошуку туристичних пам'яток."""

    city: str = Field(
        min_length=2,
        max_length=100,
        description="Назва міста"
    )

    category: Literal[
        "all",
        "architecture",
        "museum",
        "nature",
        "history",
        "entertainment"
    ] = Field(
        default="all",
        description="Категорія туристичних пам'яток"
    )

    @field_validator("city")
    @classmethod
    def normalize_city(cls, value: str) -> str:

        return value.casefold()

    @field_validator("category", mode="before")
    @classmethod
    def normalize_category(cls, value: Any) -> Any:

        if isinstance(value, str):
            return value.strip().casefold()

        return value


class BudgetItem(BaseToolInput):
    """Окрема стаття витрат."""

    name: str = Field(
        min_length=1,
        max_length=150,
        description="Назва статті витрат"
    )

    cost: float = Field(
        ge=0,
        description="Вартість статті витрат"
    )


class BudgetInput(BaseToolInput):
    """Параметри розрахунку бюджету."""

    items: list[BudgetItem] = Field(
        min_length=1,
        max_length=100,
        description=(
            "Список витрат. Усі суми повинні "
            "бути в одній валюті."
        )
    )

    @field_validator("items")
    @classmethod
    def validate_items(
        cls,
        value: list[BudgetItem]
    ) -> list[BudgetItem]:

        names = [
            item.name.casefold()
            for item in value
        ]

        if len(names) != len(set(names)):
            raise ValueError(
                "Назви статей витрат не повинні повторюватися"
            )

        return value


class DistanceInput(BaseToolInput):
    """Параметри розрахунку відстані між містами."""

    origin: str = Field(
        min_length=2,
        max_length=100,
        description="Місто відправлення"
    )

    destination: str = Field(
        min_length=2,
        max_length=100,
        description="Місто призначення"
    )

    @field_validator("origin", "destination")
    @classmethod
    def normalize_city(cls, value: str) -> str:

        return value.casefold()

    @model_validator(mode="after")
    def validate_route(self) -> "DistanceInput":

        if self.origin == self.destination:
            raise ValueError(
                "Міста відправлення та призначення "
                "повинні відрізнятися"
            )

        return self


class BookingDates(BaseToolInput):
    """Період проживання в готелі."""

    check_in: Date = Field(
        description="Дата заселення YYYY-MM-DD"
    )

    check_out: Date = Field(
        description="Дата виселення YYYY-MM-DD"
    )

    @model_validator(mode="after")
    def validate_date_range(self) -> "BookingDates":

        if self.check_out <= self.check_in:
            raise ValueError(
                "Дата виселення повинна бути "
                "пізнішою за дату заселення"
            )

        return self

class BookingInput(BaseToolInput):
    """Параметри підтвердження бронювання."""

    hotel: str = Field(
        min_length=2,
        max_length=150,
        description="Назва готелю"
    )

    dates: BookingDates = Field(
        description="Дати заселення та виселення"
    )

    total_cost: float = Field(
        gt=0,
        description="Загальна вартість бронювання у гривнях"
    )

    @field_validator("hotel")
    @classmethod
    def validate_hotel(cls, value: str) -> str:

        if not any(char.isalpha() for char in value):
            raise ValueError(
                "Назва готелю повинна містити літери"
            )

        return value


class KnowledgeInput(BaseToolInput):
    """Параметри семантичного пошуку."""

    query: str = Field(
        min_length=3,
        max_length=500,
        description=(
            "Конкретний пошуковий запит "
            "до туристичної бази знань"
        )
    )

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:

        if not any(char.isalnum() for char in value):
            raise ValueError(
                "Запит повинен містити змістовний текст"
            )

        return value


class ToolExecutionLog(TypedDict):
    """Запис про виконання інструмента."""

    step: int
    tool_name: str
    args: dict[str, Any]
    status: Literal["success", "error"]
    error_code: str | None
    result: str
    duration_ms: float
    timestamp: str


class PendingToolCall(TypedDict):
    """Інструмент, який очікує виконання."""

    id: str
    name: str
    args: dict[str, Any]


class GuardedState(TypedDict):
    """Стан ReAct-агента із захисними механізмами."""

    # Історія повідомлень
    messages: Annotated[
        list[BaseMessage],
        add_messages
    ]

    # Контроль кількості кроків
    step_count: int
    max_steps: int

    # Контроль часу виконання
    elapsed_seconds: float
    timeout_seconds: int

    # Детекція повторних викликів
    last_tool_signature: str | None
    repeated_call_count: int

    # Історія виконання інструментів
    tool_history: list[ToolExecutionLog]

    # Контроль Agentic RAG
    rag_call_count: int
    max_rag_calls: int

    # Human-in-the-Loop
    pending_tool_call: PendingToolCall | None
    approval_decision: Literal[
        "approve",
        "reject"
    ] | None

    booking_completed: bool

    # Результат виконання
    completed: bool
    stop_reason: str | None
    final_answer: str | None


class Plan(BaseModel):
    """Структурований план виконання завдання."""

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid"
    )

    goal: str = Field(
        min_length=1,
        description="Основна мета користувача"
    )

    steps: list[str] = Field(
        min_length=1,
        max_length=10,
        description=(
            "Послідовність конкретних кроків "
            "для досягнення мети"
        )
    )

    @field_validator("steps")
    @classmethod
    def validate_steps(
        cls,
        value: list[str]
    ) -> list[str]:

        steps = [step.strip() for step in value]

        if any(not step for step in steps):
            raise ValueError(
                "Кроки плану не можуть бути порожніми"
            )

        normalized = [
            step.casefold()
            for step in steps
        ]

        if len(normalized) != len(set(normalized)):
            raise ValueError(
                "Кроки плану не повинні повторюватися"
            )

        return steps


class ReplanDecision(BaseModel):
    """Рішення щодо подальшого виконання плану."""

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid"
    )

    action: Literal[
        "continue",
        "replan",
        "finish"
    ] = Field(
        description="Наступна дія агента"
    )

    updated_steps: list[str] | None = Field(
        default=None,
        description=(
            "Оновлені невиконані кроки плану. "
            "Обов'язкові для action=replan"
        )
    )

    reasoning: str = Field(
        min_length=1,
        description="Коротке обґрунтування рішення"
    )

    @model_validator(mode="after")
    def validate_decision(self) -> "ReplanDecision":

        if self.action == "replan":

            if not self.updated_steps:
                raise ValueError(
                    "Для replan необхідні оновлені кроки"
                )

            self.updated_steps = Plan(
                goal="Оновлення плану",
                steps=self.updated_steps
            ).steps

        elif self.updated_steps is not None:
            raise ValueError(
                "updated_steps дозволені лише для replan"
            )

        return self


class StepResult(TypedDict):
    """Результат виконання одного кроку плану."""

    step_index: int
    step: str

    status: Literal[
        "success",
        "error",
        "partial"
    ]

    answer: str | None
    tool_history: list[ToolExecutionLog]

    react_steps: int
    elapsed_seconds: float

    stop_reason: str | None

class ReplanLog(TypedDict):
    """Запис про рішення модуля перепланування."""

    iteration: int
    step_index: int
    action: Literal["continue", "replan", "finish"]
    reasoning: str
    previous_plan: list[str]
    updated_plan: list[str]
    applied: bool

class PlanExecuteState(TypedDict):
    """Стан Plan-and-Execute агента."""

    # Історія діалогу
    messages: Annotated[
        list[BaseMessage],
        add_messages
    ]

    # Мета та план
    goal: str
    plan: list[str]
    current_step: int

    # Результати виконаних кроків
    results: list[StepResult]

    # Стан вкладеного ReAct
    react_state: GuardedState | None

    # Загальна історія інструментів
    tool_history: list[ToolExecutionLog]

    # Контроль ітерацій
    iteration_count: int
    max_iterations: int

    # Контроль перепланувань
    replan_count: int
    max_replans: int

    # Метрики виконання
    total_react_steps: int
    elapsed_seconds: float

    # Human-in-the-Loop
    pending_tool_call: PendingToolCall | None

    approval_decision: Literal[
        "approve",
        "reject"
    ] | None

    booking_completed: bool

    # Фінальний результат
    completed: bool
    stop_reason: str | None
    final_answer: str | None

    replan_history: list[ReplanLog]


# ==========================================================
# KNOWLEDGE BASE SCHEMAS
# ==========================================================


class KnowledgeDocument(BaseModel):

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid"
    )

    id: str = Field(
        min_length=1,
        max_length=100,
        description="Унікальний ідентифікатор документа"
    )

    title: str = Field(
        min_length=3,
        max_length=200,
        description="Назва документа"
    )

    category: Literal[
        "city_guide",
        "travel_rules",
        "transport",
        "travel_tips"
    ] = Field(
        description="Категорія документа"
    )

    city: str | None = Field(
        default=None,
        min_length=2,
        max_length=100,
        description="Місто, якого стосується документ"
    )

    content: str = Field(
        min_length=20,
        max_length=10000,
        description="Текст документа для семантичного пошуку"
    )

    source: str = Field(
        min_length=1,
        max_length=200,
        description="Джерело інформації"
    )

    @field_validator("city")
    @classmethod
    def normalize_city(
        cls,
        value: str | None
    ) -> str | None:

        if value is None:
            return None

        return value.casefold()


class KnowledgeSearchResult(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False
    )

    id: str = Field(
        description="Ідентифікатор документа"
    )

    title: str = Field(
        description="Назва документа"
    )

    category: str = Field(
        description="Категорія документа"
    )

    city: str | None = Field(
        default=None,
        description="Місто"
    )

    content: str = Field(
        description="Текст знайденого документа"
    )

    source: str = Field(
        description="Джерело інформації"
    )

    distance: float = Field(
        ge=0,
        description="Відстань між векторами"
    )