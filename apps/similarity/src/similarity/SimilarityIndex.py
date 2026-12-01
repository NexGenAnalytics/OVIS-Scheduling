from dataclasses import dataclass
from .Dataset import Dataset

@dataclass(frozen=True)
class SimilarityIndex:
    converter: str
    feature_names: tuple[str, ...]
    dataset: Dataset
    distance: str
    # Per resource, keyed like RESOURCES: fitted distance and no-match cutoff.
    fitted: dict[str, object]
    cutoffs: dict[str, float]
