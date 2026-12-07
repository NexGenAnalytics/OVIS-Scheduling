from dataclasses import dataclass

@dataclass(frozen=True)
class Job:
    """LAMMPS deck text and its positive particle count."""

    deck: str
    particle_count: float
