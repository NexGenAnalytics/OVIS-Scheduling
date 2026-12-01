import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from common.Simulation import Simulation
from common.parsing import parse_inputdeck

from similarity.buildindex import build_index, save_index
from similarity.nearest import load_index, query
from similarity.profile import build_dataset

class TestSimilarity(unittest.TestCase):

    def test_saved_index_reuses_feature_columns_and_run_maxima(self) -> None:
        first = "variable alpha equal 0\nrun 100\n"
        second = "variable beta equal 2\nrun 100\n"
        simulations = [
            Simulation(1, "first_32k", 4, 1024, 20, 32000, parse_inputdeck(first)),
            Simulation(2, "second_64k", 8, 4096, 35, 64000, parse_inputdeck(second)),
        ]
        dataset = build_dataset(simulations, {simulation.name: 100 for simulation in simulations})
        self.assertEqual(dataset.columns, ("alpha", "beta"))
        self.assertEqual(dataset.X.tolist(), [
            [0.0, 0.0, 1.0, 0.0, 32000.0],
            [0.0, 2.0, 0.0, 1.0, 64000.0],
        ])

        with TemporaryDirectory() as directory:
            path = Path(directory) / "index.joblib"
            save_index(build_index(dataset, "changed_params"), path)
            matches = query(load_index(path), first.replace("run 100", "run 200"), 32000, k=1)

        for name, expected in {"memory": 1024.0, "cpu": 4.0, "duration": 40.0}.items():
            with self.subTest(resource=name):
                self.assertEqual(matches[name].neighbors, ["first_32k"])
                self.assertEqual(matches[name].distance, 0.0)
                self.assertTrue(matches[name].matched)
                self.assertAlmostEqual(matches[name].predicted, expected)
