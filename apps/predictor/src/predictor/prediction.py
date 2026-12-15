from dataclasses import replace
import math
from pathlib import Path
from typing import Literal, TypedDict

from similarity.index import DEFAULT_PATH_INDEX
from similarity.nearest import load_index, query, valid_estimate
from similarity.profile import RESOURCES

from .job import Job

Tier = Literal["similarity", "extra_trees", "full_node"]

class Prediction(TypedDict):
    """Per-node memory in kB, duration in seconds, and peak CPU in cores."""

    mem_peak: float
    mem_upper: float
    duration: float
    duration_upper: float
    cpu: float
    confidence: float
    tiers: dict[str, Tier]
    neighbors: dict[str, list[str]]


def no_match(prediction: Prediction) -> bool:
    """Whether any resource needed a fallback."""
    return prediction["confidence"] < 1.0


class Predictor:
    """Load a similarity index once and reuse it across job submissions."""

    def __init__(
        self, index_path: Path = DEFAULT_PATH_INDEX, *, memory_budget_kb: float, cores_per_node: int = 48
    ) -> None:
        if type(memory_budget_kb) not in (int, float) or not 0 < memory_budget_kb < math.inf:
            raise ValueError("Memory budget must be finite and positive in kB.")
        if type(cores_per_node) is not int or cores_per_node <= 0:
            raise ValueError("Cores per node must be a positive integer.")
        self._index = load_index(index_path)
        self._full_node = {
            "memory": memory_budget_kb,
            "cpu": cores_per_node,
            "duration": float(self._index.dataset.observed[:, RESOURCES.index("duration")].max()),
        }

    def predict(self, job: Job) -> Prediction:
        matches = query(self._index, job.deck, job.particle_count, k=3)
        tiers: dict[str, Tier] = {}
        for name, match in matches.items():
            if match.matched:
                tiers[name] = "similarity"
            elif valid_estimate(match.predicted, match.upper):
                tiers[name] = "extra_trees"
            else:
                tiers[name] = "full_node"
                value = self._full_node[name]
                matches[name] = replace(match, predicted=value, upper=value)

        memory, duration = matches["memory"], matches["duration"]
        # Any last-resort estimate requires exclusive placement, even for CPU or duration.
        mem_upper = memory.upper
        if "full_node" in tiers.values():
            mem_upper = max(mem_upper, self._full_node["memory"])

        return Prediction(
            mem_peak=memory.predicted,
            mem_upper=mem_upper,
            duration=duration.predicted,
            duration_upper=duration.upper,
            cpu=matches["cpu"].predicted,
            confidence=sum(match.matched for match in matches.values()) / len(matches),
            tiers=tiers,
            neighbors={name: match.neighbors for name, match in matches.items()},
        )
