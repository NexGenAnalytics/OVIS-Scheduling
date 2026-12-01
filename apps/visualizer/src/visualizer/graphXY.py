from collections import Counter

import matplotlib.pyplot as plt

from common.parsing import deck_variables
from common.simulation import Simulation

def display_xy(simulations: list[Simulation], x: str, y: str) -> None:
    x_values = []
    y_values = []
    for simulation in simulations:
        variables = {
            **deck_variables(simulation.inputdeck),
            "particlecount": simulation.particlecount,
            "totaltime": simulation.totaltime,
            "maxmemory": simulation.maxmemory,
            "maxcpu": simulation.maxcpu,
        }
        try:
            x_value, y_value = float(variables[x]), float(variables[y])
        except (KeyError, TypeError, ValueError):
            continue  # Missing or not numeric in this deck.
        x_values.append(x_value)
        y_values.append(y_value)

    if not x_values:
        print(f"No simulations have numeric values for both {x!r} and {y!r}.")
        return

    # Repeat runs land on the same point, so size each point by how many share it.
    point_counts = Counter(zip(x_values, y_values))
    coordinates, counts = zip(*point_counts.most_common())
    plot_x, plot_y = zip(*coordinates)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(plot_x, plot_y, alpha=0.7, s=[24 * count for count in counts], edgecolors="white", linewidths=0.6)
    ax.set(xscale="log", yscale="log")
    ax.set(xlabel=x, ylabel=y, title=f"{y} vs {x} ({len(x_values)} runs)")
    ax.grid(True, which="major", alpha=0.25)

    fig.tight_layout()
    plt.show()
