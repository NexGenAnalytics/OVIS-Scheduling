from dataclasses import dataclass
from pathlib import Path

from sklearn.ensemble import ExtraTreesRegressor

from .dataset import Dataset

DEFAULT_PATH_INDEX = Path("outputs/similarity/index.joblib")

@dataclass(frozen=True)
class SimilarityIndex:
    converter: str
    dataset: Dataset
    distance: str
    fitted: dict[str, object]
    cutoffs: dict[str, float]
    regressors: dict[str, ExtraTreesRegressor]
