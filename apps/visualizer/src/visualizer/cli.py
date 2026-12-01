import argparse
from common.metrics import filter_metric, max_value
from .correlation import display_correlation
from .filegraph import display_graph
from .graphXY import display_xy
from .histogram import display_histogram
from .variablegraph import display_vs_graph

def define_args():
    parser = argparse.ArgumentParser(description="Plot CPU and memory usage.")

    commands = parser.add_mutually_exclusive_group(required=True)
    commands.add_argument(
        "--file", metavar="PATH", help="Plot one run over time.")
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

    args = parser.parse_args()
    return args

def main() -> None:
    print("V, start")

    args = define_args()

    match vars(args):
        case {"file": str(path_file)}:
            display_graph(path_file)
        case {"histogram_memory": True}:
            display_histogram("memory")
        case {"histogram_cpu": True}:
            display_histogram("cpu")
        case {"x": str(variable_name)}:
            display_vs_graph(variable_name)
        case {"xy": [x_variable, y_variable]}:
            display_xy(x_variable, y_variable)
        case {"correlation": True}:
            display_correlation()

    print("V, end")
