from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from record_particles import parse_counts  # noqa: E402

class TestParseCounts(unittest.TestCase):
    """Particle counts are a model input, so a miscount silently corrupts every run it touches."""

    def test_created_atoms_through_completed_run(self) -> None:
        log = "Created 32000 atoms\nLoop time of 1.0 on 48 procs for 100 steps with 32000 atoms\nTotal wall time: 0:00:01"
        self.assertEqual(parse_counts(log), (32000, 32000, True))

    def test_deposit_grows_and_evaporate_shrinks(self) -> None:
        log = "\n".join([
            "Created 100 atoms",
            "Loop time of 1.0 on 48 procs for 10 steps with 150 atoms",
            "Deleted 20 atoms, new total = 130",
            "Loop time of 1.0 on 48 procs for 10 steps with 90 atoms",
            "Total wall time: 0:00:02",
        ])
        self.assertEqual(parse_counts(log), (150, 90, True))

    def test_killed_mid_run_counts_the_run_in_progress(self) -> None:
        log = "Created 100 atoms\nLoop time of 1.0 on 48 procs for 10 steps with 100 atoms\nCreated 400 atoms"
        self.assertEqual(parse_counts(log), (500, 500, False))

    def test_no_atoms_gives_no_counts(self) -> None:
        self.assertEqual(parse_counts("units lj\n"), (None, None, False))
