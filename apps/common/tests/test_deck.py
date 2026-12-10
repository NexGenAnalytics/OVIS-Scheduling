import math
from pathlib import Path
import unittest

from common.deck_validation import UnsupportedDeck
from common.decker import DECK_FEATURE_NAMES, define_deck, find_total_steps
from common.parsing import parse_inputdeck

DECKS = Path(__file__).resolve().parents[3] / "data" / "input-decks" / "lammps"

BASE = """units lj
atom_style atomic
lattice fcc 0.8442
region box block 0 40 0 40 0 40
create_box 1 box
pair_style lj/cut 2.5
pair_coeff 1 1 1.0 1.0 2.5
fix 1 all nve
"""

def vector(content: str) -> list[float]:
    return define_deck(parse_inputdeck(content))

class TestDeckSchema(unittest.TestCase):
    """Saved indexes and models rely on one fixed, finite feature vector per deck."""

    def test_schema_is_fixed_unique_and_finite(self) -> None:
        self.assertEqual(len(DECK_FEATURE_NAMES), len(set(DECK_FEATURE_NAMES)))
        for content in ("", BASE, "units real\natom_style hybrid full sphere\nneighbor 1 mystery\nrun 0"):
            with self.subTest(content=content):
                values = vector(content)
                self.assertEqual(len(values), len(DECK_FEATURE_NAMES))
                self.assertTrue(all(math.isfinite(value) for value in values))

    def test_supported_bundled_decks_share_the_schema(self) -> None:
        decks = sorted(DECKS.glob("in.*"))
        supported = 0
        for path in decks:
            with self.subTest(deck=path.name):
                try:
                    values = vector(path.read_text())
                except UnsupportedDeck:
                    continue
                supported += 1
                self.assertEqual(len(values), len(DECK_FEATURE_NAMES))
                self.assertTrue(all(math.isfinite(value) for value in values))
        self.assertGreater(supported, 0)

    def test_total_steps_follow_command_order(self) -> None:
        # Duration is normalized by atom-steps, so miscounted steps skew every duration prediction.
        variables = "variable n equal 2^3\nrun ${n}\nvariable n equal 20\nrun 12\nrun v_n\nrun 0"
        self.assertEqual(find_total_steps(parse_inputdeck(variables)), [40.0, 1.0])
        upto = "run 10\nrun 30 upto\nreset_timestep 5\nrun 15 upto\nrun 2"
        self.assertEqual(find_total_steps(parse_inputdeck(upto)), [42.0, 1.0])
        restart = "read_restart restart.bin\nrun 200 upto\nrun v_unknown\nrun 10"
        self.assertEqual(find_total_steps(parse_inputdeck(restart)), [10.0, 1.0])
