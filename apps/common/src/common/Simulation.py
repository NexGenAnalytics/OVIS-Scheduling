from dataclasses import dataclass

from .Feature import Feature

@dataclass(frozen=True)
class Simulation:
    id: int
    name: str
    maxcpu: float # cores
    # Peak memory of any one node above its idle baseline.
    maxmemory: float # kB
    totaltime: int # seconds
    particlecount: float # particles
    inputdeck: list[Feature]
