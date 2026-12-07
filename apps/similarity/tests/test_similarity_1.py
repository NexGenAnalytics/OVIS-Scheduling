import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from common.converters import CONVERTERS
from common.simulation import Simulation
from common.parsing import parse_inputdeck

from similarity.buildindex import build_index, save_index
from similarity.nearest import load_index, query
from similarity.profile import build_dataset

class TestSimilarity(unittest.TestCase):

    def test_saved_index_round_trips_fixed_features_and_run_targets(self) -> None:
        converter = CONVERTERS["lammps"]
        first = "units lj\npair_style lj/cut 2.5\nrun 100\n"
        second = "units metal\npair_style eam\nrun 100\n"
        simulations = [
            Simulation(1, "first_32k", 1, 48, 1, 4, 1024, 20, 32000, parse_inputdeck(first)),
            Simulation(2, "second_64k", 1, 48, 1, 8, 4096, 35, 64000, parse_inputdeck(second)),
        ]
        dataset = build_dataset(simulations, converter)
        self.assertEqual(dataset.feature_names, converter.feature_names())
        self.assertEqual(dataset.X.shape, (2, len(converter.feature_names())))

        with TemporaryDirectory() as directory:
            path = Path(directory) / "index.joblib"
            save_index(build_index(dataset, "changed_params"), path)
            matches = query(load_index(path), first, 32000, k=1)

        for name, expected in {"memory": 1024.0, "cpu": 4.0, "duration": 20.0}.items():
            with self.subTest(resource=name):
                self.assertEqual(matches[name].neighbors, ["first_32k"])
                self.assertEqual(matches[name].distance, 0.0)
                self.assertTrue(matches[name].matched)
                self.assertAlmostEqual(matches[name].predicted, expected)
