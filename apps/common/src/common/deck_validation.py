import re

from common.feature import Feature
from common.scalars import BRACED_VARIABLE, resolve_scalar, update_variable

VARIABLE_REFERENCE = re.compile(r"\$|\bv_[A-Za-z_0-9]+")
CONTROL_COMMANDS = {"include", "if", "jump", "next", "rerun"}
ITERATING_STYLES = {"loop", "uloop", "universe"}


class UnsupportedDeck(ValueError):
    """The deck needs semantics outside the static feature extractor."""

    def __init__(self, feature: Feature, reason: str) -> None:
        location = f"line {feature.line}: " if feature.line is not None else ""
        super().__init__(f"{location}{reason}")


def _check_variable(feature: Feature, variables: dict[str, str]) -> None:
    name, style, *values = feature.arguments
    if "$" in name or "$" in style:
        raise UnsupportedDeck(feature, f"variable name or style uses substitution: {name} {style}")
    if style in ITERATING_STYLES:
        raise UnsupportedDeck(feature, f"variable {name} uses the {style} style")
    if style == "index" and name in variables:
        raise UnsupportedDeck(feature, f"repeated definition of index variable {name}")
    if style not in ("equal", "index"):
        return

    for value in values:
        for match in BRACED_VARIABLE.finditer(value):
            reference = match.group(0)
            if resolve_scalar(reference, variables) is None:
                raise UnsupportedDeck(feature, f"cannot resolve {reference} in variable {name}")
        if "$" in BRACED_VARIABLE.sub("", value):
            raise UnsupportedDeck(feature, f"unsupported substitution in variable {name}: {value}")


def validate_static_deck(inputdeck: list[Feature]) -> None:
    """Reject control flow or variable uses that could make the vector incomplete."""
    variables: dict[str, str] = {}
    for feature in inputdeck:
        command = feature.command
        if command in CONTROL_COMMANDS or "$" in command:
            raise UnsupportedDeck(feature, f"unsupported command {command}")
        if command == "variable" and len(feature.arguments) >= 2:
            _check_variable(feature, variables)
            update_variable(feature.arguments, variables)
            continue
        if command == "print":
            continue

        for argument in feature.arguments:
            if VARIABLE_REFERENCE.search(argument) and resolve_scalar(argument, variables) is None:
                raise UnsupportedDeck(feature, f"cannot resolve {argument} in {command}")

        if command == "run" and "every" in feature.arguments[1:]:
            commands = feature.arguments[feature.arguments.index("every", 1) + 2:]
            if commands != ["NULL"]:
                raise UnsupportedDeck(feature, "unsupported commands in run every")
