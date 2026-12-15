# NGA-OVIS

NexGen Analytics work for Sandia's OVIS/LDMS: predict a job's peak memory, CPU and duration when it is submitted, so a scheduler can co-locate jobs without exceeding node memory. The roadmap is in the pinned Roadmap issue.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows: .\.venv\Scripts\activate
pip install -r requirements.txt
```

## Data

Measured runs are committed under `data/`; see [data/README.md](data/README.md). New runs are collected on the cluster with the scripts in [scripts/](scripts/README.md).

## Apps

CLI entry points are in `apps/<name>/src/<name>/cli.py`. Every command reads `data/` unless given `--data`.

- `common`: deck parsing, the fixed deck feature vector, and run loading.
- `predictor`: provides the shared `Predictor.predict(job) -> Prediction` API.
- `similarity`: predicts from the most similar measured runs, and cross-validates that against regressors.
- `visualizer`: plots of runs and deck variables.
- `scheduler`: JSON prediction caller and placement drafts, to be rebuilt as a simulator.

```bash
similarity evaluate                        # accuracy of every neighbor method and regressor
similarity build --distance forest         # save the index to outputs/similarity/index.joblib
similarity nearest --input data/input-decks/lammps/in.lj_base_256k_160k --particle-count 256000 --k 3

scheduler predict --input data/input-decks/lammps/in.lj_base_256k_160k --particle-count 256000 \
    --memory-budget-kb 180000000 --cores-per-node 48

visualizer --hmemory                       # histogram of peak job memory (also --hcpu)
visualizer --xy nx maxmemory              # a deck variable or run measure against another
visualizer --correlation                   # Spearman correlations between deck variables
visualizer --file data/ldms/cpu_mpi_omp/lj_base_256k_160k/10932163/ldms_metrics.csv
```

Run `similarity build` before predicting, including when upgrading an index that predates the fallback models. Set `--memory-budget-kb` to the memory available to jobs above the node's idle baseline. The example uses an illustrative budget. The core count defaults to 48.

The JSON prediction records a [tier per resource](apps/similarity/README.md#prediction-fallbacks) in `tiers`. The scheduler reserves `mem_upper`. If any resource needs the `full_node` fallback, this reserves at least the whole node.

## Results

`similarity evaluate` on 219 runs (Dec. 1 2026), as median error / within ±20% / underestimated by >20%. CPU is omitted: every run uses about 48 cores.

| Held out | Method | Memory | Duration |
|---|---|---|---|
| Deck | `forest k=3` | 0.9% / 92% / 5.5% | 13.6% / 58% / 21% |
| Deck | `forest k=3 + extra_trees` | 0.9% / 92% / 5.5% | 14.1% / 58% / 21% |
| Deck | `regressor extra_trees` | 1.3% / 90% / 5.5% | 16.4% / 57% / 22% |
| Deck | `regressor mlp` | 4.1% / 82% / 8.7% | 24.7% / 46% / 27% |
| Family | `forest k=3` | 2.0% / 88% / 5.5% | 25.6% / 44% / 27% |
| Family | `forest k=3 + extra_trees` | 1.7% / 85% / 5.0% | 24.1% / 44% / 28% |
| Family | `regressor extra_trees` | 2.3% / 82% / 5.0% | 23.1% / 43% / 29% |
| Family | `regressor mlp` | 6.0% / 73% / 16.0% | 51.6% / 31% / 49% |

Most runs sit near the ~1.8 GB per-node MPI floor, so memory errors look smaller than they will on larger decks. Repeat runs of one deck differ by up to 100% in duration, which bounds how well duration can be predicted.
