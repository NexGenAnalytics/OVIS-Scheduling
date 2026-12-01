import math

import numpy as np

from common.converters import LammpsConverter
from common.Simulation import Simulation

from .Dataset import Dataset
from .family import family_of

RESOURCES = ("memory", "cpu", "duration")

def measure(simulation: Simulation) -> list[float] | None:
    memory, cpu = simulation.maxmemory, simulation.maxcpu
    duration = simulation.totaltime
    if not all(math.isfinite(value) for value in (memory, cpu, duration)):
        return None
    if memory <= 0 or cpu <= 0 or duration < 0:
        return None
    return [float(memory), float(cpu), max(float(duration), 1.0)]

def resource_scales(converter: LammpsConverter, deck, particle_count: float) -> list[float]:
    # Only duration is size-normalized: memory carries a fixed per-rank MPI overhead that dwarfs small decks.
    return [1.0, 1.0, converter.work(deck, particle_count)]

def from_targets(
    targets: float | np.ndarray, scales: float | np.ndarray
) -> np.ndarray | np.float64:
    return np.exp(targets) * scales

def build_dataset(simulations: list[Simulation], converter: LammpsConverter) -> Dataset:
    measured = [
        (simulation, observed)
        for simulation in simulations
        if simulation.particlecount > 0 and (observed := measure(simulation)) is not None
    ]
    if not measured:
        raise ValueError("No simulations with usable resource measurements and particle counts.")
    print(f"- Measurable {len(measured)} of {len(simulations)} simulations")

    return Dataset(
        names=[simulation.name for simulation, _ in measured],
        families=[family_of(simulation.name) for simulation, _ in measured],
        X=np.asarray([
            converter.featurize(simulation.inputdeck, simulation.particlecount)
            for simulation, _ in measured
        ], dtype=float),
        particle_counts=np.asarray([simulation.particlecount for simulation, _ in measured], dtype=float),
        observed=np.asarray([observed for _, observed in measured], dtype=float),
        scales=np.asarray([
            resource_scales(converter, simulation.inputdeck, simulation.particlecount)
            for simulation, _ in measured
        ], dtype=float),
        feature_names=converter.feature_names(),
    )
