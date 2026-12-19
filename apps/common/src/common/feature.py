from dataclasses import dataclass, field

@dataclass(frozen=True)
class Feature:
    """One input-deck command and its arguments."""
    command: str
    arguments: list[str]
    line: int | None = field(default=None, compare=False)
