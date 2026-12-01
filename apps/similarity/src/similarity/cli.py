import argparse
from .buildindex import build_index_main
from common.loading import load_simulations
from .Dataset import Dataset
from .distances import DISTANCES
from .evaluate import display_evaluation
from .nearest import display_nearest
from pathlib import Path
from .profile import build_dataset
from .work import find_total_steps

DEFAULT_PATH_INDEX = Path("outputs/similarity/index.joblib")

def init_parser() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="similarity")
    commands = parser.add_subparsers(dest="command", required=True)

    evaluate_parser = commands.add_parser(
        "evaluate",
        help="Compare deck distances by nearest-neighbor prediction error.")
    evaluate_parser.add_argument("--simu", type=Path, required=True)

    build_parser = commands.add_parser(
        "build", help="Fit distances on all runs and save the index.")
    build_parser.add_argument("--simu", type=Path, required=True)
    build_parser.add_argument("--distance", choices=DISTANCES, default="forest")

    nearest_parser = commands.add_parser(
        "nearest", help="Find the known runs most similar to a deck.")
    nearest_parser.add_argument("--input", type=Path, required=True)
    nearest_parser.add_argument("--particle-count", type=float, required=True)
    nearest_parser.add_argument(
        "--k", type=int, default=3, help="Number of neighbors to average.")

    args = parser.parse_args()
    return args

def load_dataset(path: Path) -> Dataset:
    simulations = load_simulations(path)
    deck_dir = path / "lammps_input_decks"
    steps_by_name = {
        name: find_total_steps((deck_dir / f"in.{name}").read_text(encoding="utf-8"))[0]
        for name in {simulation.name for simulation in simulations}
    }
    return build_dataset(simulations, steps_by_name)

def main() -> None:
    print("SI, start")

    args = init_parser()

    if args.command == "evaluate":
        dataset = load_dataset(args.simu)
        display_evaluation(dataset)
    elif args.command == "build":
        dataset = load_dataset(args.simu)
        build_index_main(dataset, args.distance, DEFAULT_PATH_INDEX)
    elif args.command == "nearest":
        display_nearest(DEFAULT_PATH_INDEX, args.input, args.particle_count, args.k)
    else:
        print("> bad arguments")

    print("SI, end")
