import argparse
from pathlib import Path

from common.converters import CONVERTERS
from common.loading import load_simulations

from .buildindex import build_index_main
from .dataset import Dataset
from .distances import DISTANCES
from .evaluate import display_evaluation
from .nearest import display_nearest
from .profile import build_dataset

DEFAULT_PATH_INDEX = Path("outputs/similarity/index.joblib")
# Deck features carry no resource config, so the index compares runs of one config only.
REFERENCE_CONFIGURATION = (1, 48, 1)  # nodes, ntasks, omp_num_threads

def init_parser() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="similarity")
    commands = parser.add_subparsers(dest="command", required=True)

    evaluate_parser = commands.add_parser(
        "evaluate",
        help="Compare deck distances by nearest-neighbor prediction error.")
    evaluate_parser.add_argument("--data", type=Path, default=Path("data"), help="Data directory (default: data).")

    build_parser = commands.add_parser(
        "build", help="Fit distances on all runs and save the index.")
    build_parser.add_argument("--data", type=Path, default=Path("data"), help="Data directory (default: data).")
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
    simulations = [
        simulation for simulation in load_simulations(path)
        if (simulation.nodes, simulation.ntasks, simulation.omp_num_threads) == REFERENCE_CONFIGURATION
    ]
    return build_dataset(simulations, CONVERTERS["lammps"])

def main() -> None:
    args = init_parser()

    if args.command == "evaluate":
        dataset = load_dataset(args.data)
        display_evaluation(dataset)
    elif args.command == "build":
        dataset = load_dataset(args.data)
        build_index_main(dataset, args.distance, DEFAULT_PATH_INDEX)
    else:
        display_nearest(DEFAULT_PATH_INDEX, args.input, args.particle_count, args.k)

