from common.Feature import Feature
from common.decker import define_deck
from common.parsing import parse_inputdeck

class LammpsConverter:
    name = "lammps"

    def parse(self, content: str) -> list[Feature]:
        return parse_inputdeck(content)

    def featurize(self, deck: list[Feature], columns: tuple[str, ...], particle_count: float) -> list[float]:
        return [*define_deck(deck, columns), particle_count]

CONVERTERS = {
    "lammps": LammpsConverter(),
}
