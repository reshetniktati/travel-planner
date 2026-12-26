from typing import Any

from errors import ErrorCode

from schemas import (
    ToolSuccess,
    ToolFailure,
    ToolErrorDetail
)


def success_response(
    data: dict[str, Any]
) -> str:
    """Формує JSON-рядок успішної відповіді."""

    response = ToolSuccess(data=data)

    return response.model_dump_json()


def error_response(
    code: ErrorCode,
    message: str
) -> str:
    """Формує JSON-рядок із помилкою."""

    response = ToolFailure(
        error=ToolErrorDetail(
            code=code,
            message=message
        )
    )

    return response.model_dump_json()