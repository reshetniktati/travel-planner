import json

import pytest

from uuid import UUID

from pydantic import ValidationError, TypeAdapter

from schemas import ToolResponse

from tools import (
    booking_confirm,
    DOMAIN_TOOL_MAP,
    RISKY_TOOLS,
    RISKY_TOOL_MAP,
    RISKY_TOOL_NAMES
)


@pytest.fixture
def booking_args():
    return {
        "hotel": "Barcelona Central Hotel",
        "dates": {
            "check_in": "2027-06-15",
            "check_out": "2027-06-18"
        },
        "total_cost": 12000
    }

def test_booking_success(booking_args):
    raw_result = booking_confirm.invoke(
        booking_args
    )

    assert isinstance(raw_result, str)

    TypeAdapter(ToolResponse).validate_json(
        raw_result
    )

    result = json.loads(raw_result)

    assert result["status"] == "success"

    data = result["data"]

    assert data["booking_status"] == "confirmed"
    assert data["hotel"] == booking_args["hotel"]
    assert data["check_in"] == "2027-06-15"
    assert data["check_out"] == "2027-06-18"
    assert data["nights"] == 3
    assert data["total_cost"] == 12000
    assert data["currency"] == "UAH"
    assert data["simulated"] is True
    assert data["source"] == "mock_booking"


def test_booking_id_is_valid_uuid(booking_args):
    result = json.loads(
        booking_confirm.invoke(booking_args)
    )

    booking_id = result["data"]["booking_id"]

    assert str(UUID(booking_id)) == booking_id


def test_booking_ids_are_unique(booking_args):
    first = json.loads(
        booking_confirm.invoke(booking_args)
    )

    second = json.loads(
        booking_confirm.invoke(booking_args)
    )

    assert (
        first["data"]["booking_id"]
        != second["data"]["booking_id"]
    )


@pytest.mark.parametrize(
    "check_in,check_out,expected_nights",
    [
        ("2027-06-15", "2027-06-16", 1),
        ("2027-06-15", "2027-06-18", 3),
        ("2027-06-28", "2027-07-02", 4),
        ("2027-12-30", "2028-01-02", 3)
    ]
)
def test_booking_nights(
    booking_args,
    check_in,
    check_out,
    expected_nights
):
    booking_args["dates"] = {
        "check_in": check_in,
        "check_out": check_out
    }

    result = json.loads(
        booking_confirm.invoke(booking_args)
    )

    assert result["status"] == "success"

    assert (
        result["data"]["nights"]
        == expected_nights
    )


@pytest.mark.parametrize(
    "check_in,check_out",
    [
        ("2027-06-18", "2027-06-15"),
        ("2027-06-15", "2027-06-15"),
        ("invalid", "2027-06-18"),
        ("2027-06-15", "invalid")
    ]
)
def test_booking_invalid_dates(
    booking_args,
    check_in,
    check_out
):
    booking_args["dates"] = {
        "check_in": check_in,
        "check_out": check_out
    }

    with pytest.raises(ValidationError):
        booking_confirm.invoke(booking_args)

@pytest.mark.parametrize(
    "total_cost",
    [0, -100, float("inf"), float("nan")]
)
def test_booking_invalid_cost(
    booking_args,
    total_cost
):
    booking_args["total_cost"] = total_cost

    with pytest.raises(ValidationError):
        booking_confirm.invoke(booking_args)


@pytest.mark.parametrize(
    "hotel",
    ["", " ", "12345"]
)
def test_booking_invalid_hotel(
    booking_args,
    hotel
):
    booking_args["hotel"] = hotel

    with pytest.raises(ValidationError):
        booking_confirm.invoke(booking_args)


def test_booking_cost_rounding(booking_args):
    booking_args["total_cost"] = 12000.125

    result = json.loads(
        booking_confirm.invoke(booking_args)
    )

    assert result["data"]["total_cost"] == 12000.13


def test_booking_internal_error(
    monkeypatch,
    booking_args
):
    def broken_uuid():
        raise RuntimeError("UUID generation failed")

    monkeypatch.setattr(
        "tools.uuid4",
        broken_uuid
    )

    result = json.loads(
        booking_confirm.invoke(booking_args)
    )

    assert result["status"] == "error"

    assert (
        result["error"]["code"]
        == "INTERNAL_ERROR"
    )

def test_risky_tools_count():
    assert len(RISKY_TOOLS) == 1
    assert len(RISKY_TOOL_MAP) == 1


def test_booking_is_risky():
    assert "booking_confirm" in RISKY_TOOL_NAMES

    assert (
        RISKY_TOOL_MAP["booking_confirm"]
        is booking_confirm
    )


def test_booking_not_in_domain_tools():
    assert "booking_confirm" not in DOMAIN_TOOL_MAP


def test_risky_tool_names_are_immutable():
    assert isinstance(
        RISKY_TOOL_NAMES,
        frozenset
    )