from dataclasses import dataclass
import math
from pathlib import Path

import joblib
import numpy as np

from common.converters import CONVERTERS

from .distances import nearest
from .index import SimilarityIndex
from .profile import RESOURCES, from_targets, resource_scales

UNITS = {"memory": "kB", "cpu": "cores", "duration": "s"}

@dataclass(frozen=True)
class Match:
    """A resource estimate. Only a usable neighbor prediction counts as a match."""

    neighbors: list[str]
    distance: float
    cutoff: float
    predicted: float
    upper: float
    matched: bool

def valid_estimate(predicted: float, upper: float) -> bool:
    return 0 < predicted <= upper < math.inf

def _scaled_estimate(target: float, upper: float, scale: float) -> tuple[float, float]:
    # Rounding can put the average just above the largest individual target.
    return float(from_targets(target, scale)), float(from_targets(max(upper, target), scale))

def load_index(path: Path) -> SimilarityIndex:
    message = "Incompatible similarity index. Rebuild with 'similarity build'."
    try:
        index = joblib.load(path)
    except (AttributeError, ModuleNotFoundError) as error:
        raise ValueError(message) from error
    if (
        not isinstance(index, SimilarityIndex)
        or index.converter not in CONVERTERS
        or set(getattr(index, "regressors", {})) != set(RESOURCES)
        or index.dataset.feature_names != CONVERTERS[index.converter].feature_names()
        or index.dataset.X.shape[1] != len(index.dataset.feature_names)
    ):
        raise ValueError(message)
    return index

def query(
    index: SimilarityIndex, content: str, particle_count: float, k: int
) -> dict[str, Match]:
    if not math.isfinite(particle_count) or particle_count <= 0:
        raise ValueError("--particle-count must be a positive finite number.")
    if k < 1:
        raise ValueError("--k must be at least 1.")

    converter = CONVERTERS[index.converter]
    deck = converter.parse(content)
    x = np.asarray([converter.featurize(deck, particle_count)], dtype=float)
    scales = resource_scales(converter, deck, particle_count)

    targets = index.dataset.targets
    matches = {}
    for resource, name in enumerate(RESOURCES):
        distances = index.fitted[name].pairwise(x, index.dataset.X)[0]
        resource_targets = targets[:, resource]
        target, indices = nearest(distances, resource_targets, k)
        distance = float(distances[indices[0]])
        cutoff = index.cutoffs[name]
        predicted, upper = _scaled_estimate(target, resource_targets[indices].max(), scales[resource])
        matched = distance <= cutoff and valid_estimate(predicted, upper)
        if not matched:
            # Trees predict log targets, so average before undoing the log and job scaling.
            votes = np.array([tree.predict(x)[0] for tree in index.regressors[name].estimators_])
            predicted, upper = _scaled_estimate(votes.mean(), votes.max(), scales[resource])
        matches[name] = Match(
            neighbors=[index.dataset.names[i] for i in indices],
            distance=distance,
            cutoff=cutoff,
            predicted=predicted,
            upper=upper,
            matched=matched,
        )
    return matches

def display_nearest(
    model_path: Path, inputdeck_path: Path, particle_count: float, k: int
) -> None:
    index = load_index(model_path)
    inputdeck = inputdeck_path.read_text(encoding="utf-8")
    matches = query(index, inputdeck, particle_count, k)

    for resource, match in matches.items():
        route = f"{', '.join(match.neighbors)} (distance {match.distance:.3g}, cutoff {match.cutoff:.3g})"
        if match.matched:
            print(f"{resource:<9} predicted {match.predicted:,.1f} {UNITS[resource]}  <- {route}")
        else:
            print(f"{resource:<9} no good match  <- {route}")
