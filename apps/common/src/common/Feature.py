from dataclasses import dataclass

@dataclass(frozen=True)
class Feature:
    """One input-deck command and its arguments."""
    command: str
    arguments: list[str]
