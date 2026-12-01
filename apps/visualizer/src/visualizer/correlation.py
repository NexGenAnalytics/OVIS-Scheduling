import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from common.parsing import deck_variables
from common.simulation import Simulation

MIN_PAIRED_RUNS = 10
FEATURES = ["nx", "ny", "L", "nsteps", "temp", "rho", "rc"]

def display_correlation(simulations: list[Simulation]) -> None:
    rows = []
    for simulation in simulations:
        variables = deck_variables(simulation.inputdeck)
        row = {name: variables[name] for name in FEATURES if name in variables}
        row["particle count"] = simulation.particlecount
        rows.append(row)

    datas = pd.DataFrame(rows, columns=["particle count", *FEATURES]).apply(pd.to_numeric, errors="coerce")
    # Pairs seen in fewer runs give unstable correlations, so leave them blank.
    correlations = datas.corr(method="spearman", min_periods=MIN_PAIRED_RUNS)

    _, ax = plt.subplots(figsize=(10, 6))
    ax.set_title(f"Spearman correlations across {len(simulations)} successful simulations")
    sns.heatmap(correlations, ax=ax, vmin=-1, vmax=1, cmap="RdBu", annot=True, linewidths=0.4, linecolor="white")
    plt.show()
