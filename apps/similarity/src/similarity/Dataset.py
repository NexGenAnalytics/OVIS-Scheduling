from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Dataset:
  names: list[str]
  families: list[str]
  X: np.ndarray
  particle_counts: np.ndarray
  # Measured peak per-node job memory (kB), peak CPU (cores) and duration (s) per run.
  observed: np.ndarray
  # Divisors that make each resource comparable across run sizes.
  scales: np.ndarray
