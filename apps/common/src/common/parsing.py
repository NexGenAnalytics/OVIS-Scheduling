from collections.abc import Iterator
from .feature import Feature
from collections import defaultdict
import csv
from io import StringIO
import shlex

def parse_baseline(content: str) -> dict[int, dict[str, float]]:
    """Idle value per node, then per metric."""
    baseline: dict[int, dict[str, float]] = defaultdict(dict)
    for row in csv.DictReader(StringIO(content)):
        comp_id = int(row["component_id"])
        baseline[comp_id][row["metric"]] = float(row["value"])
    return dict(baseline)

def _parse_features(content: str) -> Iterator[Feature]:
    pending = ""

    for line_number, line in enumerate(content.splitlines(), start=1):
        if not pending:
            first_line = line_number
        # LAMMPS joins lines ending in '&' before tokenizing the command.
        if line.rstrip().endswith("&"):
            pending += line.rstrip()[:-1] + " "
            continue
        line, pending = pending + line, ""
        try:
            tokens = shlex.split(line, comments=True, posix=True)
        except ValueError as error:
            raise ValueError(f"Invalid input-deck line {first_line}") from error

        if not tokens:
            continue

        command, *arguments = tokens

        yield Feature(command, arguments, first_line)

    if pending:
        raise ValueError("Unterminated input-deck continuation")

def parse_inputdeck_commands(content: str) -> Iterator[tuple[str, list[str]]]:
    for feature in _parse_features(content):
        yield feature.command, feature.arguments

def parse_inputdeck(content: str) -> list[Feature]:
    return list(_parse_features(content))

def deck_variables(inputdeck: list[Feature]) -> dict[str, str]:
    """First value of each `variable` command, by variable name."""
    return {
        feature.arguments[0]: feature.arguments[2]
        for feature in inputdeck
        if feature.command == "variable" and len(feature.arguments) >= 3
    }
