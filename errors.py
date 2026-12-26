from enum import StrEnum


class ErrorCode(StrEnum):
    """Стандартизовані коди помилок агента."""

    # Помилки валідації
    VALIDATION_ERROR = "VALIDATION_ERROR"
    INVALID_DATE = "INVALID_DATE"
    INVALID_AMOUNT = "INVALID_AMOUNT"
    INVALID_DATE_RANGE = "INVALID_DATE_RANGE"

    # Доменні помилки
    CITY_NOT_FOUND = "CITY_NOT_FOUND"
    WEATHER_NOT_FOUND = "WEATHER_NOT_FOUND"
    CURRENCY_NOT_SUPPORTED = "CURRENCY_NOT_SUPPORTED"
    ATTRACTIONS_NOT_FOUND = "ATTRACTIONS_NOT_FOUND"
    DISTANCE_NOT_FOUND = "DISTANCE_NOT_FOUND"

    # Помилки інструментів
    TOOL_NOT_FOUND = "TOOL_NOT_FOUND"
    TOOL_EXECUTION_ERROR = "TOOL_EXECUTION_ERROR"

    # Захисні механізми
    MAX_STEPS_EXCEEDED = "MAX_STEPS_EXCEEDED"
    TIMEOUT_EXCEEDED = "TIMEOUT_EXCEEDED"
    REPEATED_TOOL_CALL = "REPEATED_TOOL_CALL"
    MAX_REPLANS_EXCEEDED = "MAX_REPLANS_EXCEEDED"
    RAG_LIMIT_EXCEEDED = "RAG_LIMIT_EXCEEDED"

    # Human-in-the-Loop
    BOOKING_REJECTED = "BOOKING_REJECTED"
    APPROVAL_REQUIRED = "APPROVAL_REQUIRED"
    DUPLICATE_BOOKING = "DUPLICATE_BOOKING"

    # Agentic RAG
    KNOWLEDGE_NOT_FOUND = "KNOWLEDGE_NOT_FOUND"
    RETRIEVAL_ERROR = "RETRIEVAL_ERROR"

    # Загальні помилки
    INTERNAL_ERROR = "INTERNAL_ERROR"


class ToolError(Exception):
    """Доменний виняток із кодом помилки."""

    def __init__(
        self,
        code: ErrorCode,
        message: str
    ) -> None:
        super().__init__(message)

        self.code = code
        self.message = message