"""Length-based check implementation."""

from collections.abc import Sized
from typing import Any, Self, override

from pydantic import Field, model_validator

from ..core import Trace
from ..core.check import Check
from ..core.extraction import JSONPathStr, NoMatch, resolve
from ..core.result import CheckResult


@Check.register("length_between")
class LengthBetween[InputType, OutputType, TraceType: Trace](  # pyright: ignore[reportMissingTypeArgument]
    Check[InputType, OutputType, TraceType]
):
    """Check that the length of a trace value falls within a range.

    The value at ``target_key`` must be a sized value: a string, list, tuple,
    set or dict. Its length is compared against ``min_length`` and
    ``max_length``; a bound that is omitted is not checked, so a check can
    assert only a maximum, only a minimum, or both.

    Comparison checks compare the value itself and cannot measure it, so this
    check covers assertions such as a reply staying under a character budget or
    a returned list holding at least a given number of items.

    Attributes
    ----------
    target_key : JSONPathStr
        JSONPath expression to extract the value from the trace. Defaults to
        "trace.last.outputs", the last interaction's outputs.
    min_length : int | None
        Smallest accepted length, inclusive. Omitted when None.
    max_length : int | None
        Largest accepted length, inclusive. Omitted when None.

    Examples
    --------
    Bound a reply's character count::

        check = LengthBetween(max_length=280)

    Require a list of at least three extracted items::

        check = LengthBetween(
            target_key="trace.last.outputs.entities",
            min_length=3,
        )
    """

    target_key: JSONPathStr = Field(
        default="trace.last.outputs",
        description=(
            "JSONPath expression to extract the value whose length is checked. "
            "Defaults to 'trace.last.outputs' which extracts the last "
            "interaction's outputs."
        ),
    )
    min_length: int | None = Field(
        default=None,
        ge=0,
        description="Smallest accepted length, inclusive. Omitted when None.",
    )
    max_length: int | None = Field(
        default=None,
        ge=0,
        description="Largest accepted length, inclusive. Omitted when None.",
    )

    @model_validator(mode="after")
    def validate_bounds(self) -> Self:
        """Validate that the bounds are usable."""
        if self.min_length is None and self.max_length is None:
            raise ValueError(
                "At least one of min_length or max_length must be provided."
            )
        if (
            self.min_length is not None
            and self.max_length is not None
            and self.min_length > self.max_length
        ):
            raise ValueError("min_length must not be greater than max_length.")
        return self

    @override
    async def run(self, trace: TraceType) -> CheckResult:
        value = resolve(trace, self.target_key)
        details: dict[str, Any] = {
            "target_key": self.target_key,
            "value": value,
            "min_length": self.min_length,
            "max_length": self.max_length,
        }

        if isinstance(value, NoMatch):
            return CheckResult.error(
                message=f"No value found for key '{self.target_key}'.",
                details=details,
            )

        if isinstance(value, bytes | bytearray) or not isinstance(value, Sized):
            return CheckResult.error(
                message=(
                    f"Value at key '{self.target_key}' has no length: "
                    f"{type(value).__name__}."
                ),
                details=details,
            )

        length = len(value)
        details["length"] = length

        if self.min_length is not None and length < self.min_length:
            return CheckResult.failure(
                message=(
                    f"Length of the value at key '{self.target_key}' is {length}, "
                    f"below the minimum of {self.min_length}."
                ),
                details=details,
            )

        if self.max_length is not None and length > self.max_length:
            return CheckResult.failure(
                message=(
                    f"Length of the value at key '{self.target_key}' is {length}, "
                    f"above the maximum of {self.max_length}."
                ),
                details=details,
            )

        return CheckResult.success(
            message=(
                f"Length of the value at key '{self.target_key}' is {length}, "
                "within the expected range."
            ),
            details=details,
        )
