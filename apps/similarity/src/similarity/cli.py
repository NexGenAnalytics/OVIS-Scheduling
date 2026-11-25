import argparse
from .buildindex import build_index_main
from .distances import DISTANCES
from .evaluate import display_evaluation
from .nearest import display_nearest
from pathlib import Path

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

def main() -> None:
  print("SI, start")

  args = init_parser()

  if args.command == "evaluate":
    display_evaluation(args.simu)
  elif args.command == "build":
    build_index_main(DEFAULT_PATH_INDEX, args.simu, args.distance)
  elif args.command == "nearest":
    display_nearest(DEFAULT_PATH_INDEX, args.input, args.particle_count, args.k)
  else:
    print("> bad arguments")

  print("SI, end")
