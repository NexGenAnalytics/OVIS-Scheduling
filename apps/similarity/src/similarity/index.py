from dataclasses import dataclass
from pathlib import Path

from .dataset import Dataset

DEFAULT_PATH_INDEX = Path("outputs/similarity/index.joblib")
DECK_FEATURE_VERSION = 1

@dataclass(frozen=True)
class SimilarityIndex:
    converter: str
    dataset: Dataset
    distance: str
    # Per resource, keyed like RESOURCES: fitted distance and no-match cutoff.
    fitted: dict[str, object]
    cutoffs: dict[str, float]
    deck_feature_version: int
