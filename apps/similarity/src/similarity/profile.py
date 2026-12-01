import math

import numpy as np

from common.Simulation import Simulation
from common.converters import CONVERTERS
from common.decker import numeric_features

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

def resource_scales(particle_count: float, steps: float) -> list[float]:
    return [1.0, 1.0, particle_count * max(steps, 1.0)]

def from_targets(
    targets: float | np.ndarray, scales: float | np.ndarray
) -> np.ndarray | np.float64:
    return np.exp(targets) * scales

def build_dataset(
    simulations: list[Simulation],
    steps_by_name: dict[str, float],
) -> Dataset:
    measured = [
        (simulation, observed)
        for simulation in simulations
        if simulation.particlecount > 0 and (observed := measure(simulation)) is not None
    ]
    if not measured:
        raise ValueError("No simulations with usable resource measurements and particle counts.")

    columns = tuple(sorted({
        name for simulation, _ in measured for name in numeric_features(simulation.inputdeck)
    }))
    print(f"- Measurable {len(measured)} of {len(simulations)} simulations")

    baseline_count = sum(bool(simulation.baseline) for simulation, _ in measured)
    print(f"- {baseline_count} had a memory baseline.")

    converter = CONVERTERS["lammps"]
    return Dataset(
        names=[simulation.name for simulation, _ in measured],
        families=[family_of(simulation.name) for simulation, _ in measured],
        X=np.asarray([
            converter.featurize(simulation.inputdeck, columns, simulation.particlecount)
            for simulation, _ in measured
        ], dtype=float),
        particle_counts=np.asarray([simulation.particlecount for simulation, _ in measured], dtype=float),
        observed=np.asarray([observed for _, observed in measured], dtype=float),
        scales=np.asarray([
            resource_scales(simulation.particlecount, steps_by_name[simulation.name])
            for simulation, _ in measured
        ], dtype=float),
        columns=columns,
    )
