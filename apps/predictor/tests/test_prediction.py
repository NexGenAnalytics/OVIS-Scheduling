import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from common.converters import CONVERTERS
from common.simulation import Simulation
from similarity.buildindex import build_index, save_index
from similarity.profile import build_dataset

from predictor.prediction import Job, Predictor, no_match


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

    def test_prediction_round_trips_as_json_with_scaled_bounds(self) -> None:
        save_index(self.index, self.index_path)
        prediction = Predictor(self.index_path).predict(Job(self.deck, 32000))

        self.assertEqual(json.loads(json.dumps(prediction, allow_nan=False)), prediction)
        self.assertEqual(set(prediction), {
            "mem_peak", "mem_upper", "duration", "duration_upper", "cpu",
            "confidence", "neighbors",
        })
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
        save_index(self.index, self.index_path)
        prediction = Predictor(self.index_path).predict(Job(self.deck, 32001))

        self.assertTrue(no_match(prediction))
        self.assertEqual(prediction["confidence"], 2 / 3)
        self.assertIsNone(prediction["mem_peak"])
        self.assertIsNone(prediction["mem_upper"])
        self.assertEqual(prediction["neighbors"]["memory"], ["first_32k", "second_64k"])
        self.assertIsNotNone(prediction["duration"])
        self.assertIsNotNone(prediction["cpu"])

        prediction["confidence"] = 1.0
        self.assertFalse(no_match(prediction))
