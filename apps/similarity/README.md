# Similarity

Predicts a deck's peak memory, CPU and duration from the most similar measured runs. Runs come from `common.loading`, which keeps only runs with an idle memory baseline.

## How a prediction is made

1. The deck is parsed into the fixed feature vector (`DECK_FEATURE_NAMES` plus particle count).
2. For each resource, a fitted distance ranks every known run by similarity to the deck.
3. The prediction is the inverse-distance-weighted average of the `k` nearest runs' targets. Memory and CPU are predicted directly; duration is predicted per atom-step and scaled back by the deck's particle count times its total steps.
4. If even the nearest run is farther than the resource's cutoff, `similarity nearest` reports "no good match". The cutoff is the 90th percentile of nearest-run distances when each deck is held out.

## Prediction fallbacks

`Predictor(memory_budget_kb=..., cores_per_node=48).predict(job)` selects a tier independently for memory, CPU and duration. An estimate must be finite and positive, with an upper estimate at least as large as its point estimate.

| Tier | When used | Point estimate | Memory and duration upper estimates |
|---|---|---|---|
| `similarity` | Usable match at or inside the cutoff | Weighted prediction from up to three neighbors | Largest scaled neighbor estimate |
| `extra_trees` | No usable match | Mean tree prediction in log space, converted back to job units | Largest scaled tree estimate |
| `full_node` | No usable regression estimate | Usable memory budget, node core count or longest training duration | Same as the fallback value |

The forest distance and fallback share the same fitted Extra Trees model. Other distances store a separate regressor per resource. Both model tiers rescale duration using the submitted job's atom-steps. Their upper estimates are provisional and have no guaranteed coverage.

The JSON `tiers` field identifies which tier supplied each point estimate. `neighbors` keeps the nearest run names even when a fallback answers. `confidence` is the fraction answered by similarity, so `no_match(prediction)` remains true whenever a fallback was used.

If any resource reaches `full_node`, `mem_upper` is raised to at least the node's usable memory budget. A larger memory estimate stays visible so the scheduler can reject a job that does not fit.

## Distances (`distances.py`)

- `forest`: 1 minus the share of trees in which two decks land in the same leaf of an extra-trees model trained on the target. This is the default and the most accurate.
- `learned_weights`: weighted L1 over standardized features, with non-negative weights fitted to predict how far apart two runs' targets are.
- `euclidean`: unweighted distance over standardized features.
- `changed_params`: the number of features that differ.

## Commands

```bash
similarity evaluate                    # cross-validate every distance and regressor
similarity build --distance forest     # fit on all runs, save outputs/similarity/index.joblib
similarity nearest --input data/input-decks/lammps/in.lj_base_256k_160k --particle-count 256000 --k 3
```

## Evaluation (`evaluate.py`)

Each method is scored in two cross-validated scenarios:

- **New variant of a known family:** all repeat runs of a deck are held out together.
- **Unseen family:** every deck of a family (the problem-name prefix, such as `lj_base`) is held out together.

Columns are median relative error, the share within ±20%, the share underestimated by more than 20% (the costly error, because it causes an OOM kill), the Spearman correlation between nearest distance and error, the share flagged as no match, and the median error of the runs that matched.

The regressors in `regressors.py` (mean dummy, ridge, MLP, random forest, extra trees) are baselines for the neighbor methods. They predict the same log targets from the same features.

Each fold learns its cutoffs by holding out decks within its training data. The `forest k=3 + extra_trees` row uses the regressor for runs beyond the forest cutoff. Its `NO MATCH` column gives the fallback rate. Compare `UNDER >20%` for memory on unseen families against `forest k=3`. Full-node reservations are a scheduling precaution and are excluded from model accuracy scores.
