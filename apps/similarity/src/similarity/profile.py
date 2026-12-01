import numpy as np

from common.converters import LammpsConverter
from common.simulation import Simulation

from .dataset import Dataset

RESOURCES = ("memory", "cpu", "duration")

def family_of(name: str) -> str:
    """Problem-name prefix before the first size token, e.g. lj_base_256k_160k_seed -> lj_base."""
    prefix = []
    for token in name.split("_"):
        if token[:1].isdigit():
            break
        prefix.append(token)
    return "_".join(prefix) or name

def resource_scales(converter: LammpsConverter, deck, particle_count: float) -> list[float]:
    # Only duration is size-normalized: memory carries a fixed per-rank MPI overhead that dwarfs small decks.
    return [1.0, 1.0, converter.work(deck, particle_count)]

def from_targets(targets: float | np.ndarray, scales: float | np.ndarray) -> np.ndarray | np.float64:
    return np.exp(targets) * scales

def build_dataset(simulations: list[Simulation], converter: LammpsConverter) -> Dataset:
    if not simulations:
        raise ValueError("No simulations to build a dataset from.")
    return Dataset(
        names=[simulation.name for simulation in simulations],
        families=[family_of(simulation.name) for simulation in simulations],
        X=np.asarray([
            converter.featurize(simulation.inputdeck, simulation.particlecount)
            for simulation in simulations
        ], dtype=float),
        # The log target needs a positive duration; sub-second runs round down to 0.
        observed=np.asarray([
            [simulation.maxmemory, simulation.maxcpu, max(simulation.totaltime, 1)]
            for simulation in simulations
        ], dtype=float),
        scales=np.asarray([
            resource_scales(converter, simulation.inputdeck, simulation.particlecount)
            for simulation in simulations
        ], dtype=float),
        feature_names=converter.feature_names(),
    )
