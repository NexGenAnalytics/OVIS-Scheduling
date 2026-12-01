import argparse
from pathlib import Path

from common.loading import load_simulations

from .correlation import display_correlation
from .filegraph import display_graph
from .graphXY import display_xy
from .histogram import display_histogram
from .variablegraph import display_vs_graph

def define_args():
    parser = argparse.ArgumentParser(description="Plot CPU and memory usage.")

    commands = parser.add_mutually_exclusive_group(required=True)
    commands.add_argument(
        "--file", type=Path, metavar="PATH", help="Plot one run's ldms_metrics.csv over time.")
    commands.add_argument(
        "--hmemory", dest="histogram_memory", action="store_true")
    commands.add_argument(
        "--hcpu", dest="histogram_cpu", action="store_true")
    commands.add_argument(
        "--x",
        metavar="VARIABLE",
        help="Plot an input variable against max memory."
    )
    commands.add_argument(
        "--xy",
        nargs=2,
        metavar=("X_VARIABLE", "Y_VARIABLE"),
        help="Plot one feature against another."
    )
    commands.add_argument(
        "--correlation", dest="correlation", action="store_true")

    parser.add_argument("--data", type=Path, default=Path("data"), help="Data directory (default: data).")
    args = parser.parse_args()
    return args

def main() -> None:
    args = define_args()
    if args.file:
        display_graph(args.file)
        return

    simulations = load_simulations(args.data)
    match vars(args):
        case {"histogram_memory": True}:
            display_histogram(simulations, "memory")
        case {"histogram_cpu": True}:
            display_histogram(simulations, "cpu")
        case {"x": str(variable_name)}:
            display_vs_graph(simulations, variable_name)
        case {"xy": [x_variable, y_variable]}:
            display_xy(simulations, x_variable, y_variable)
        case {"correlation": True}:
            display_correlation(simulations)
