from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Dataset:
    names: list[str]
    families: list[str]
    X: np.ndarray
    particle_counts: np.ndarray
    # Measured maximum active memory (kB), maximum CPU (cores) and duration (s).
    observed: np.ndarray
    # Divisors that make each resource comparable across run sizes.
    scales: np.ndarray
    columns: tuple[str, ...]

    @property
    def feature_names(self) -> tuple[str, ...]:
        return (*self.columns, *(f"{name}:present" for name in self.columns), "particle_count")

    @property
    def targets(self) -> np.ndarray:
        return np.log(self.observed / self.scales)

    @property
    def log_atoms(self) -> np.ndarray:
        return np.log(self.particle_counts)
