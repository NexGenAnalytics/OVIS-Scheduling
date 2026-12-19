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

    def test_unsupported_deck_has_no_estimates_or_neighbors(self) -> None:
        save_index(self.index, self.index_path)
        predictor = Predictor(self.index_path)
        examples = {
            "include &\n other.in\n": "line 4: unsupported command include",
            "variable i loop 3\nlabel loop\nrun 100\nnext i\njump SELF loop\n": "uses the loop style",
            'if "1 == 1" then "run 100"\n': "unsupported command if",
            "jump other.in\n": "unsupported command jump",
            "run ${missing}\n": "cannot resolve ${missing} in run",
            "set group all mol v_bid\nvariable bid atom x\n": "line 4: cannot resolve v_bid in set",
            "variable q atom x\nvariable q delete\nset group all charge v_q\n": "line 6: cannot resolve v_q in set",
            "variable x atom 2*v_missing\n": "cannot resolve v_missing in variable x",
            "variable n equal ramp(1,2)\nrun v_n\n": "line 5: cannot resolve v_n in run",
            "variable cutoff equal ramp(1,2)\npair_style lj/cut ${cutoff}\n": "cannot resolve ${cutoff}",
            "variable t equal ramp(1,2)\nfix 1 all nvt temp v_t 1 1\nrun 10\n": "line 5: cannot resolve v_t in fix",
            'run 100 every 10 "include other.in"\n': "unsupported commands in run every",
        }
        for commands, reason in examples.items():
            with self.subTest(commands=commands), self.assertLogs("predictor.prediction", "WARNING") as logs:
                prediction = predictor.predict(Job(self.deck + commands, 32000))
                self.assertIn(reason, logs.output[0])
                self.assertEqual(json.loads(json.dumps(prediction, allow_nan=False)), prediction)
                self.assertTrue(no_match(prediction))
                self.assertEqual(prediction["confidence"], 0.0)
                self.assertEqual(prediction["neighbors"], {"memory": [], "cpu": [], "duration": []})
                for resource in ("mem_peak", "mem_upper", "duration", "duration_upper", "cpu"):
                    self.assertIsNone(prediction[resource])

    def test_static_scalar_variable_matches_equivalent_literal_deck(self) -> None:
        save_index(self.index, self.index_path)
        predictor = Predictor(self.index_path)
        deck = self.deck.replace("run 100", "variable steps equal 10^2\nrun ${steps}")
        prediction = predictor.predict(Job(deck, 32000))
        self.assertEqual(prediction, predictor.predict(Job(self.deck, 32000)))
        self.assertEqual(prediction["confidence"], 1.0)

    def test_string_index_variable_matches_literal_style(self) -> None:
        save_index(self.index, self.index_path)
        predictor = Predictor(self.index_path)
        deck = self.deck.replace("units lj", "variable system index lj\nunits ${system}")
        self.assertEqual(predictor.predict(Job(deck, 32000)), predictor.predict(Job(self.deck, 32000)))
