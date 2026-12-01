from dataclasses import dataclass

@dataclass(frozen=True)
class Match:
    neighbors: list[str]
    distance: float
    cutoff: float
    predicted: float

    @property
    def matched(self) -> bool:
        return self.distance <= self.cutoff
