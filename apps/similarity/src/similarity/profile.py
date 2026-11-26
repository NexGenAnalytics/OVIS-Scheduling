from common.converters import CONVERTERS
from common.Simulation import Simulation
from .Dataset import Dataset
from .family import family_of
import math
import numpy as np
from predicter.decker import numeric_features

MEMORY_METRICS = ("mem_anon_kb", "mem_shmem_kb")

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

def build_dataset(
  simulations: list[Simulation],
  converter = CONVERTERS["lammps"]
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

  names = [s.name for s, _ in measured]
  families = [family_of(s.name) for s, _ in measured]
  X = np.asarray([converter.featurize(s.inputdeck, columns, s.particlecount) for s, _ in measured], dtype=float)
  particle_counts = np.asarray([s.particlecount for s, _ in measured], dtype=float)
  observed = np.asarray([observed for _, observed in measured], dtype=float)
  # scales = np.asarray([resource_scales(s.particlecount, ) for s, _ in measured], dtype=float)

  return Dataset(
    names = names, families = families, X = X,
    particle_counts = particle_counts, observed = observed, scales=scales,
  )
