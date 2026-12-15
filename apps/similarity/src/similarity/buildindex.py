from pathlib import Path

import joblib
import numpy as np

from .dataset import Dataset
from .distances import DISTANCES, ForestProximity
from .evaluate import distance_cutoff
from .index import SimilarityIndex
from .profile import RESOURCES
from .regressors import create_extra_trees

def build_index(dataset: Dataset, distance: str) -> SimilarityIndex:
    targets = dataset.targets
    names = np.asarray(dataset.names)
    fitted, cutoffs, regressors = {}, {}, {}
    for resource, name in enumerate(RESOURCES):
        y = targets[:, resource]
        cutoffs[name] = distance_cutoff(dataset.X, y, names, distance)
        model = DISTANCES[distance]().fit(dataset.X, y)
        fitted[name] = model
        if isinstance(model, ForestProximity):
            regressors[name] = model.forest_
        else:
            regressors[name] = create_extra_trees().fit(dataset.X, y)
    return SimilarityIndex("lammps", dataset, distance, fitted, cutoffs, regressors)

def save_index(index: SimilarityIndex, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(index, path)

def build_index_main(dataset: Dataset, distance: str, path: Path) -> None:
    the_index = build_index(dataset, distance)
    save_index(the_index, path)
    print(f"Saved {distance} index of {len(dataset.names)} runs to {path}")
