from pathlib import Path

import joblib
import numpy as np

from .dataset import Dataset
from .distances import DISTANCES
from .evaluate import CUTOFF_PERCENTILE, out_of_fold_nearest
from .index import DECK_FEATURE_VERSION, SimilarityIndex
from .profile import RESOURCES

def build_index(dataset: Dataset, distance: str) -> SimilarityIndex:
    targets = dataset.targets
    fitted, cutoffs = {}, {}
    for resource, name in enumerate(RESOURCES):
        nearest_distances = out_of_fold_nearest(dataset, distance, resource)
        cutoffs[name] = float(np.percentile(nearest_distances, CUTOFF_PERCENTILE))
        fitted[name] = DISTANCES[distance]().fit(dataset.X, targets[:, resource])
    return SimilarityIndex("lammps", dataset, distance, fitted, cutoffs, DECK_FEATURE_VERSION)

def save_index(index: SimilarityIndex, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(index, path)

def build_index_main(dataset: Dataset, distance: str, path: Path) -> None:
    the_index = build_index(dataset, distance)
    save_index(the_index, path)
    print(f"Saved {distance} index of {len(dataset.names)} runs to {path}")
