import logging
import math
from pathlib import Path
from typing import TypedDict

from common.deck_validation import UnsupportedDeck
from similarity.index import DEFAULT_PATH_INDEX
from similarity.nearest import load_index, query
from similarity.profile import RESOURCES

from .job import Job

class Prediction(TypedDict):
    """
    Per-node memory in kB, duration in seconds, and peak CPU in cores.

    (i): Use the largest of up to three neighbor estimates scaled to the
    submitted job.
    """

    mem_peak: float | None
    mem_upper: float | None # (i)
    duration: float | None
    duration_upper: float | None # (i)
    cpu: float | None
    confidence: float # fraction of resources with usable matches
    neighbors: dict[str, list[str]] # lists run names


def no_match(prediction: Prediction) -> bool:
    """Whether any resource lacks a usable match."""
    return prediction["confidence"] < 1.0


class Predictor:
    """Load a similarity index once and reuse it across job submissions."""

    def __init__(self, index_path: Path = DEFAULT_PATH_INDEX) -> None:
        self._index = load_index(index_path)

    def predict(self, job: Job) -> Prediction:
        try:
            matches = query(self._index, job.deck, job.particle_count, k=3)
        except UnsupportedDeck as error:
            logging.getLogger(__name__).warning("Low-confidence LAMMPS deck: %s", error)
            matches = {}
        usable = {
            name: match for name, match in matches.items()
            if match.matched and math.isfinite(match.predicted) and math.isfinite(match.upper)
        }
        memory = usable.get("memory")
        duration = usable.get("duration")
        cpu = usable.get("cpu")

        return Prediction(
            mem_peak=memory.predicted if memory else None,
            mem_upper=memory.upper if memory else None,
            duration=duration.predicted if duration else None,
            duration_upper=duration.upper if duration else None,
            cpu=cpu.predicted if cpu else None,
            confidence=len(usable) / len(RESOURCES),
            neighbors={name: matches[name].neighbors if name in matches else [] for name in RESOURCES},
        )
