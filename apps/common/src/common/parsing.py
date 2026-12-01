from collections.abc import Iterator
from .Feature import Feature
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

def parse_inputdeck_commands(content: str) -> Iterator[tuple[str, list[str]]]:
    pending = ""

    for line_number, line in enumerate(content.splitlines(), start=1):
        # LAMMPS joins lines ending in '&' before tokenizing the command.
        if line.rstrip().endswith("&"):
            pending += line.rstrip()[:-1] + " "
            continue
        line, pending = pending + line, ""
        try:
            tokens = shlex.split(line, comments=True, posix=True)
        except ValueError as error:
            raise ValueError(f"Invalid input-deck {line_number}") from error

        if not tokens:
            continue

        command, *arguments = tokens

        yield command, arguments

    if pending:
        raise ValueError("Unterminated input-deck continuation")

def parse_inputdeck(content: str) -> list[Feature]:
    return [Feature(command, arguments) for command, arguments in parse_inputdeck_commands(content)]

def deck_variables(inputdeck: list[Feature]) -> dict[str, str]:
    """First value of each `variable` command, by variable name."""
    return {
        feature.arguments[0]: feature.arguments[2]
        for feature in inputdeck
        if feature.command == "variable" and len(feature.arguments) >= 3
    }
