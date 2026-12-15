from itertools import cycle
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from common.converters import CONVERTERS
from common.simulation import Simulation
from similarity.buildindex import build_index, save_index
from similarity.profile import RESOURCES, build_dataset

from predictor.job import Job
from predictor.prediction import Prediction, Predictor, no_match


class TestPrediction(unittest.TestCase):
    def setUp(self) -> None:
        converter = CONVERTERS["lammps"]
        self.deck = "units lj\npair_style lj/cut 2.5\nrun 100\n"
        second = "units metal\npair_style eam\nrun 400\n"
        dataset = build_dataset([
            Simulation(
                id=1, name="first_32k", nodes=1, ntasks=48, omp_num_threads=1,
                maxcpu=4, maxmemory=1024, totaltime=20, particlecount=32000,
                inputdeck=converter.parse(self.deck),
            ),
            Simulation(
                id=2, name="second_64k", nodes=1, ntasks=48, omp_num_threads=1,
                maxcpu=8, maxmemory=4096, totaltime=300, particlecount=64000,
                inputdeck=converter.parse(second),
            ),
        ], converter)
        self.index = build_index(dataset, "changed_params")
        directory = self.enterContext(TemporaryDirectory())
        self.index_path = Path(directory) / "index.joblib"

    def predict(self, particles: int = 32001, budget: int = 8192) -> Prediction:
        save_index(self.index, self.index_path)
        predictor = Predictor(self.index_path, memory_budget_kb=budget, cores_per_node=16)
        prediction = predictor.predict(Job(self.deck, particles))
        self.assertEqual(json.loads(json.dumps(prediction, allow_nan=False)), prediction)
        self.assertGreaterEqual(prediction["mem_upper"], prediction["mem_peak"])
        self.assertGreaterEqual(prediction["duration_upper"], prediction["duration"])
        for key in ("mem_peak", "duration", "cpu"):
            self.assertGreater(prediction[key], 0)
        return prediction

    def test_prediction_round_trips_as_json_with_scaled_bounds(self) -> None:
        prediction = self.predict(32000)
        self.assertEqual(set(prediction), {
            "mem_peak", "mem_upper", "duration", "duration_upper", "cpu",
            "confidence", "neighbors", "tiers",
        })
        self.assertEqual(prediction["tiers"], dict.fromkeys(RESOURCES, "similarity"))
        self.assertAlmostEqual(prediction["mem_peak"], 1024, places=6)
        self.assertAlmostEqual(prediction["mem_upper"], 4096)
        self.assertAlmostEqual(prediction["duration"], 20)
        self.assertAlmostEqual(prediction["duration_upper"], 37.5)
        self.assertAlmostEqual(prediction["cpu"], 4)
        self.assertEqual(prediction["confidence"], 1.0)
        self.assertFalse(no_match(prediction))
        self.assertEqual(prediction["neighbors"], {
            resource: ["first_32k", "second_64k"]
            for resource in ("memory", "cpu", "duration")
        })

    def test_missing_memory_match_keeps_other_estimates_and_neighbors(self) -> None:
        self.index.cutoffs["memory"] = 0.0
        # The largest tree estimate must differ from both the mean and the largest neighbor.
        votes = cycle(([math.log(1024)], [math.log(2304)]))
        with patch("sklearn.tree.ExtraTreeRegressor.predict", side_effect=votes):
            prediction = self.predict()

        self.assertTrue(no_match(prediction))
        self.assertEqual(prediction["confidence"], 2 / 3)
        self.assertEqual(prediction["tiers"], {
            "memory": "extra_trees", "cpu": "similarity", "duration": "similarity",
        })
        self.assertAlmostEqual(prediction["mem_peak"], 1536)
        self.assertAlmostEqual(prediction["mem_upper"], 2304)
        self.assertEqual(prediction["neighbors"]["memory"], ["first_32k", "second_64k"])
        self.assertAlmostEqual(prediction["duration_upper"], 37.5 * 32001 / 32000)

    def test_all_regressors_rescale_duration_to_submitted_work(self) -> None:
        self.index.cutoffs.update(dict.fromkeys(RESOURCES, 0.0))
        prediction = self.predict(96000)
        self.assertEqual(prediction["tiers"], dict.fromkeys(RESOURCES, "extra_trees"))
        self.assertTrue(no_match(prediction))
        self.assertEqual(prediction["confidence"], 0.0)
        self.assertAlmostEqual(prediction["mem_peak"], 2048)
        self.assertAlmostEqual(prediction["cpu"], math.sqrt(4 * 8))
        self.assertAlmostEqual(prediction["duration"], 3 * math.sqrt(20 * 37.5))

    def test_invalid_estimates_reserve_the_node(self) -> None:
        with patch("similarity.nearest.resource_scales", return_value=[float("nan"), 0, float("inf")]):
            prediction = self.predict()
        self.assertEqual(prediction["tiers"], dict.fromkeys(RESOURCES, "full_node"))
        self.assertEqual(prediction["mem_peak"], 8192)
        self.assertEqual(prediction["mem_upper"], 8192)
        self.assertEqual(prediction["cpu"], 16)
        self.assertEqual(prediction["duration"], 300)
        self.assertEqual(prediction["duration_upper"], 300)
        self.assertEqual(prediction["confidence"], 0.0)

    def test_missing_duration_reserves_at_least_the_node_without_clipping_memory(self) -> None:
        with patch("similarity.nearest.resource_scales", return_value=[1, 1, 0]):
            for budget in (8192, 2048):
                prediction = self.predict(32000, budget)
                self.assertEqual(prediction["tiers"]["duration"], "full_node")
                self.assertEqual(prediction["tiers"]["memory"], "similarity")
                self.assertAlmostEqual(prediction["mem_peak"], 1024, places=6)
                self.assertAlmostEqual(prediction["mem_upper"], max(budget, 4096))

    def test_invalid_node_capacity(self) -> None:
        for budget in (True, 0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                Predictor(self.index_path, memory_budget_kb=budget)
        for cores in (True, 0, -1, 1.5):
            with self.assertRaises(ValueError):
                Predictor(self.index_path, memory_budget_kb=8192, cores_per_node=cores)
