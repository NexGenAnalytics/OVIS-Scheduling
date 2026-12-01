from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Dataset:
    names: list[str]
    families: list[str]
    X: np.ndarray
    particle_counts: np.ndarray
    # Measured peak per-node job memory (kB), peak CPU (cores) and duration (s).
    observed: np.ndarray
    # Divisors that make each resource comparable across run sizes.
    scales: np.ndarray
    feature_names: tuple[str, ...]

    @property
    def targets(self) -> np.ndarray:
        return np.log(self.observed / self.scales)

    @property
    def log_atoms(self) -> np.ndarray:
        return np.log(self.particle_counts)
