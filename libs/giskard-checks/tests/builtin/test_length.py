"""Tests for the LengthBetween check."""

from typing import Any

import pytest
from giskard.checks import Check, CheckStatus, Interaction, LengthBetween, Trace
from pydantic import ValidationError


async def _trace(outputs: Any) -> Trace[Any, Any]:
    return await Trace.from_interactions(Interaction(inputs="prompt", outputs=outputs))


@pytest.mark.parametrize(
    "outputs",
    ["short", [1, 2, 3], (1, 2, 3), {"a": 1, "b": 2}],
)
async def test_length_within_bounds_passes(outputs: Any) -> None:
    check = LengthBetween(min_length=1, max_length=5)

    result = await check.run(await _trace(outputs))

    assert result.status == CheckStatus.PASS
    assert result.details["length"] == len(outputs)


async def test_max_length_only_passes_under_the_bound() -> None:
    check = LengthBetween(max_length=5)

    result = await check.run(await _trace("abc"))

    assert result.status == CheckStatus.PASS


async def test_length_above_the_maximum_fails() -> None:
    check = LengthBetween(max_length=2)

    result = await check.run(await _trace("abc"))

    assert result.status == CheckStatus.FAIL
    assert result.details["length"] == 3
    assert "above the maximum of 2" in result.message


async def test_length_below_the_minimum_fails() -> None:
    check = LengthBetween(min_length=2)

    result = await check.run(await _trace("a"))

    assert result.status == CheckStatus.FAIL
    assert "below the minimum of 2" in result.message


async def test_bounds_are_inclusive() -> None:
    check = LengthBetween(min_length=3, max_length=3)

    result = await check.run(await _trace("abc"))

    assert result.status == CheckStatus.PASS


async def test_value_read_from_target_key() -> None:
    check = LengthBetween(target_key="trace.last.outputs.items", min_length=2)

    result = await check.run(await _trace({"items": [1, 2]}))

    assert result.status == CheckStatus.PASS


async def test_missing_key_is_an_error() -> None:
    check = LengthBetween(target_key="trace.last.outputs.items", min_length=1)

    result = await check.run(await _trace({"other": [1]}))

    assert result.status == CheckStatus.ERROR
    assert "No value found" in result.message


async def test_value_without_a_length_is_an_error() -> None:
    check = LengthBetween(max_length=10)

    result = await check.run(await _trace(42))

    assert result.status == CheckStatus.ERROR
    assert "has no length" in result.message


def test_at_least_one_bound_is_required() -> None:
    with pytest.raises(ValidationError):
        LengthBetween()


def test_minimum_above_maximum_is_rejected() -> None:
    with pytest.raises(ValidationError):
        LengthBetween(min_length=5, max_length=2)


def test_negative_bound_is_rejected() -> None:
    with pytest.raises(ValidationError):
        LengthBetween(min_length=-1)


def test_length_between_is_exported() -> None:
    assert LengthBetween.__name__ == "LengthBetween"


def test_length_between_serialization_roundtrip() -> None:
    check = LengthBetween(
        min_length=3, max_length=10, target_key="trace.last.outputs.text"
    )

    data = check.model_dump()
    restored = Check.model_validate(data)

    assert data["kind"] == "length_between"
    assert isinstance(restored, LengthBetween)
    assert restored.target_key == "trace.last.outputs.text"
    assert restored.min_length == 3
    assert restored.max_length == 10
