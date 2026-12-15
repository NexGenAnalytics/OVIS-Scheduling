import argparse
import json
from pathlib import Path

from predictor.job import Job
from predictor.prediction import Predictor


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Placement drafts live in the '_'-prefixed modules; see issue #63."
    )
    commands = parser.add_subparsers(dest="command")
    predict = commands.add_parser("predict", help="Print a JSON prediction for a LAMMPS deck.")
    predict.add_argument("--input", type=Path, required=True)
    predict.add_argument("--particle-count", type=float, required=True)
    predict.add_argument(
        "--memory-budget-kb", type=int, required=True, help="Job memory available above idle per node."
    )
    predict.add_argument("--cores-per-node", type=int, default=48, help="Node core count (default: 48).")
    args = parser.parse_args()

    if args.command is None:
        print(parser.description)
        return

    try:
        job = Job(args.input.read_text(encoding="utf-8"), args.particle_count)
        predictor = Predictor(memory_budget_kb=args.memory_budget_kb, cores_per_node=args.cores_per_node)
        prediction = predictor.predict(job)
    except (OSError, ValueError) as error:
        predict.error(str(error))

    print(json.dumps(prediction, allow_nan=False))
