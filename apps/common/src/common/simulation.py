from dataclasses import dataclass

from .feature import Feature

@dataclass(frozen=True)
class Simulation:
    id: int
    name: str
    nodes: int
    ntasks: int # MPI ranks across all nodes
    omp_num_threads: int
    maxcpu: float # cores
    # Peak memory of any one node above its idle baseline.
    maxmemory: float # kB
    totaltime: int # seconds
    particlecount: float # particles
    inputdeck: list[Feature]
