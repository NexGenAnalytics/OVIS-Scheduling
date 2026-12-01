from common.feature import Feature
from common.decker import DECK_FEATURE_NAMES, define_deck, find_total_steps
from common.parsing import parse_inputdeck

class LammpsConverter:
    name = "lammps"

    def parse(self, content: str) -> list[Feature]:
        return parse_inputdeck(content)

    def featurize(self, deck: list[Feature], particle_count: float) -> list[float]:
        return [*define_deck(deck), float(particle_count)]

    def feature_names(self) -> tuple[str, ...]:
        return (*DECK_FEATURE_NAMES, "particle_count")

    def work(self, deck: list[Feature], particle_count: float) -> float:
        # Atom-steps: LAMMPS cost per step is roughly linear in atom count.
        steps, found = find_total_steps(deck)
        return float(particle_count) * (steps if found and steps > 0 else 1.0)

CONVERTERS = {
    "lammps": LammpsConverter(),
}
