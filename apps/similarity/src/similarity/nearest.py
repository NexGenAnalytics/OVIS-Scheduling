from dataclasses import dataclass
import math
from pathlib import Path
import sys

import joblib
import numpy as np

from common.converters import CONVERTERS
from common.deck_validation import UnsupportedDeck

from .distances import nearest
from .index import DECK_FEATURE_VERSION, SimilarityIndex
from .profile import RESOURCES, from_targets, resource_scales

UNITS = {"memory": "kB", "cpu": "cores", "duration": "s"}

@dataclass(frozen=True)
class Match:
    neighbors: list[str]
    distance: float
    cutoff: float
    predicted: float
    upper: float

    @property
    def matched(self) -> bool:
        return self.distance <= self.cutoff

def load_index(path: Path) -> SimilarityIndex:
    message = "Index uses incompatible deck features. Rebuild with 'similarity build'."
    try:
        index = joblib.load(path)
    except (AttributeError, ModuleNotFoundError) as error:
        raise ValueError(message) from error
    if (
        not isinstance(index, SimilarityIndex)
        or getattr(index, "deck_feature_version", None) != DECK_FEATURE_VERSION
        or index.converter not in CONVERTERS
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
        upper = max(target, resource_targets[indices].max())
        matches[name] = Match(
            neighbors=[index.dataset.names[i] for i in indices],
            distance=float(distances[indices[0]]),
            cutoff=index.cutoffs[name],
            predicted=float(from_targets(target, scales[resource])),
            upper=float(from_targets(upper, scales[resource])),
        )
    return matches

def display_nearest(
    model_path: Path, inputdeck_path: Path, particle_count: float, k: int
) -> None:
    index = load_index(model_path)
    inputdeck = inputdeck_path.read_text(encoding="utf-8")
    try:
        matches = query(index, inputdeck, particle_count, k)
    except UnsupportedDeck as error:
        print(f"Low-confidence LAMMPS deck: {error}", file=sys.stderr)
        return

    for resource, match in matches.items():
        route = f"{', '.join(match.neighbors)} (distance {match.distance:.3g}, cutoff {match.cutoff:.3g})"
        if match.matched:
            print(f"{resource:<9} predicted {match.predicted:,.1f} {UNITS[resource]}  <- {route}")
        else:
            print(f"{resource:<9} no good match  <- {route}")
