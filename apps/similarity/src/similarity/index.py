from dataclasses import dataclass

from .dataset import Dataset

@dataclass(frozen=True)
class SimilarityIndex:
    converter: str
    dataset: Dataset
    distance: str
    # Per resource, keyed like RESOURCES: fitted distance and no-match cutoff.
    fitted: dict[str, object]
    cutoffs: dict[str, float]
