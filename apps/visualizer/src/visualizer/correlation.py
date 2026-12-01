from common.parsing import deck_variables
from common.Simulation import Simulation
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

MIN_PAIRED_RUNS = 10

def display_correlation(simulations: list[Simulation]) -> None:

    features = ["nx", "ny", "L", "nsteps", "temp", "rho", "rc"]
    columns = ["particle count", *features]

    rows = [] # Collect one dictionary per simulation
    for s in simulations:
        variables = deck_variables(s.inputdeck)
        row = {name: variables[name] for name in features if name in variables}
        row["particle count"] = s.particlecount
        rows.append(row)

    # Build the table in the order given by columns
    datas = pd.DataFrame(rows, columns=columns)
    # Convert values to numbers and mark invalid values as missing
    datas = datas.apply(pd.to_numeric, errors="coerce")

    # Spearman correlations using runs where both variables have values (needs at
    # least MIN_PAIRED_RUNS)
    correlations = datas.corr(method="spearman", min_periods=MIN_PAIRED_RUNS)

    # ============================================================ Figure and plot
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.set_title(
        f"Spearman correlations across {len(simulations)} successful simulations"
    )

    sns.heatmap(
        correlations,
        ax=ax,
        vmin=-1, vmax=1,
        cmap="RdBu", annot=True,
        linewidths=0.4, linecolor="white"
    )

    plt.show()
