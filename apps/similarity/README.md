# Similarity

Predicts a deck's peak memory, CPU and duration from the most similar measured runs. Runs come from `common.loading`, which keeps only runs with an idle memory baseline.

## How a prediction is made

1. A static check flags `include`, `if`, `jump`, loops and references to undefined variables. Defined variables only need a static numeric value where the extractor reads a number, such as a run length or cutoff. For example, a per-atom molecule ID in `set group all mol v_bid` can be computed at runtime. Unsupported decks get a diagnostic with the source line, zero confidence and empty estimates. Supported decks are parsed into the fixed feature vector (`DECK_FEATURE_NAMES` plus particle count).
2. For each resource, a fitted distance ranks every known run by similarity to the deck.
3. The prediction is the inverse-distance-weighted average of the `k` nearest runs' targets. Memory and CPU are predicted directly; duration is predicted per atom-step and scaled back by the deck's particle count times its total steps.
4. If even the nearest run is farther than the resource's cutoff, the answer is "no good match". The cutoff is the 90th percentile of nearest-run distances when each deck is held out, so about 10% of new variants of known families are flagged.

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

Build and evaluation print the excluded deck names, reasons and run counts. Run `similarity build` to replace an index created before this check was added.

## Evaluation (`evaluate.py`)

Each method is scored in two cross-validated scenarios:

- **New variant of a known family:** all repeat runs of a deck are held out together.
- **Unseen family:** every deck of a family (the problem-name prefix, such as `lj_base`) is held out together.

Columns are median relative error, the share within ±20%, the share underestimated by more than 20% (the costly error, because it causes an OOM kill), the Spearman correlation between nearest distance and error, the share flagged as no match, and the median error of the runs that matched.

The regressors in `regressors.py` (mean dummy, ridge, MLP, random forest, extra trees) are baselines for the neighbor methods. They predict the same log targets from the same features.
