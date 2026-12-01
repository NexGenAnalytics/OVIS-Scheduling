import matplotlib.pyplot as plt
import numpy as np

from common.simulation import Simulation

def display_histogram(simulations: list[Simulation], metric: str) -> None:
    if metric == "memory":
        values = np.array([simulation.maxmemory / 1000 for simulation in simulations])  # kB -> MB
        units = "MB"
    else:
        values = np.array([simulation.maxcpu for simulation in simulations])
        units = "cores"
    print(f"Min {metric}: {values.min():.2f} {units}")
    print(f"Max {metric}: {values.max():.2f} {units}")

    median = float(np.median(values))
    p95 = float(np.percentile(values, 95))

    _, axes = plt.subplots(figsize=(10, 6))
    axes.hist(values, bins="auto", edgecolor="black", alpha=0.7, label="Simulation runs")
    axes.axvline(median, color="orange", linestyle="--", linewidth=2, label=f"Median: {median:.1f} {units}")
    axes.axvline(p95, color="red", linestyle="--", linewidth=2, label=f"P95: {p95:.1f} {units}")
    axes.set_ylabel("Number of simulation runs", labelpad=10)
    axes.set_xlabel(f"Peak job {metric} ({units})", labelpad=10)
    axes.legend()
    axes.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.show()
