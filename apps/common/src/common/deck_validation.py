import re

from common.feature import Feature
from common.scalars import BRACED_VARIABLE, resolve_scalar, resolve_token, update_variable

VARIABLE_REFERENCE = re.compile(BRACED_VARIABLE.pattern + r"|\bv_([A-Za-z_0-9]+)|\$\(?")
CONTROL_COMMANDS = {"include", "if", "jump", "next", "rerun"}
ITERATING_STYLES = {"loop", "uloop", "universe"}


class UnsupportedDeck(ValueError):
    """The deck needs semantics outside the static feature extractor."""

    def __init__(self, feature: Feature, reason: str) -> None:
        location = f"line {feature.line}: " if feature.line is not None else ""
        super().__init__(f"{location}{reason}")


class _VariableArgument(str):
    """Keep the source of a substituted token until a feature actually needs a number."""

    def __new__(cls, token: str, feature: Feature, reference: str):
        value = super().__new__(cls, token)
        value.feature = feature
        value.reference = reference
        return value


def resolved_arguments(feature: Feature, variables: dict[str, str]) -> list[str]:
    arguments = []
    for argument in feature.arguments:
        token = resolve_token(argument, variables) or argument
        if VARIABLE_REFERENCE.search(argument):
            token = _VariableArgument(token, feature, argument)
        arguments.append(token)
    return arguments


def read_scalar(value: str, variables: dict[str, str], feature: Feature | None = None) -> float | None:
    """Require a numeric value for references while preserving literal placeholders like '*'."""
    number = resolve_scalar(value, variables)
    if number is not None:
        return number
    if isinstance(value, _VariableArgument):
        feature, value = value.feature, value.reference
    if feature is not None and VARIABLE_REFERENCE.search(value):
        raise UnsupportedDeck(feature, f"cannot resolve {value} in {feature.command}")
    return None


def _check_references(feature: Feature, arguments: list[str], defined: set[str]) -> None:
    command = feature.command
    if command == "variable" and feature.arguments:
        command += f" {feature.arguments[0]}"
    for argument in arguments:
        for match in VARIABLE_REFERENCE.finditer(argument):
            if match.group() == "$(":
                continue
            if command == "print" and match.group(2) and "$(" not in argument:
                continue  # A bare v_name in printed text is literal.
            name = match.group(1) or match.group(2)
            if name is None:
                raise UnsupportedDeck(feature, f"unsupported substitution in {command}: {argument}")
            if name not in defined:
                raise UnsupportedDeck(feature, f"cannot resolve {match.group()} in {command}")


def _check_variable(feature: Feature, defined: set[str]) -> None:
    name, style, *values = feature.arguments
    if "$" in name or "$" in style:
        raise UnsupportedDeck(feature, f"variable name or style uses substitution: {name} {style}")
    if style in ITERATING_STYLES:
        raise UnsupportedDeck(feature, f"variable {name} uses the {style} style")
    if style == "index" and name in defined:
        raise UnsupportedDeck(feature, f"repeated definition of index variable {name}")
    _check_references(feature, values, defined)
    if style == "delete":
        defined.discard(name)
    else:
        defined.add(name)


def validate_static_deck(inputdeck: list[Feature]) -> None:
    """Reject control flow or variable uses that could make the vector incomplete."""
    defined: set[str] = set()
    variables: dict[str, str] = {}
    for feature in inputdeck:
        command = feature.command
        if command in CONTROL_COMMANDS or "$" in command:
            raise UnsupportedDeck(feature, f"unsupported command {command}")
        if command == "variable" and len(feature.arguments) >= 2:
            _check_variable(feature, defined)
            update_variable(feature.arguments, variables)
            continue
        _check_references(feature, feature.arguments, defined)
        if command == "group" and len(feature.arguments) >= 3 and feature.arguments[1] == "variable":
            name = resolve_token(feature.arguments[2], variables) or feature.arguments[2]
            if name not in defined:
                raise UnsupportedDeck(feature, f"cannot resolve {name} in group")
        if command in ("run", "reset_timestep") and feature.arguments:
            read_scalar(feature.arguments[0], variables, feature)
        if command == "run" and "every" in feature.arguments[1:]:
            commands = feature.arguments[feature.arguments.index("every", 1) + 2:]
            if commands != ["NULL"]:
                raise UnsupportedDeck(feature, "unsupported commands in run every")
