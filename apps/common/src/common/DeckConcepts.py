from dataclasses import dataclass

@dataclass(frozen=True)
class DeckConcepts:
    total_steps: list[float]
    units: str
    atom_style: str
    pair_styles: tuple[str, ...]
    density: list[float]
    simulation_family: str
    interaction_cutoff: list[float]
    atom_mapping: list[float]
    long_range_settings: list[float]
    execution: list[float]
    neighbor_settings: list[float]
    geometry_settings: list[float]
    interaction_settings: list[float]
    dynamics_settings: list[float]
    output_settings: list[float]
