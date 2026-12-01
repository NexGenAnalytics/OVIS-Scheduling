from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.stats import spearmanr
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import GroupKFold
from sklearn.multioutput import MultiOutputRegressor

from predicter.models import MODEL_FACTORIES, RANDOM_SEED
from .Dataset import Dataset
from .distances import DISTANCES, LearnedWeights, nearest
from .family import fit_families
from .profile import RESOURCES, from_targets

N_FOLDS = 10
NEIGHBOR_COUNTS = (1, 3)
TOLERANCE = 0.20
SCENARIOS = ("deck", "family")
# A deck farther from every known run than this share of held-out known-family
# decks gets no match.
CUTOFF_PERCENTILE = 90

@dataclass(frozen=True)
class Score:
    method: str
    median_error: float
    within_tolerance: float
    underestimated: float
    # Spearman correlation between nearest-neighbor distance and error; None for
    # regressors.
    distance_error_correlation: float | None
    # Share of runs beyond the distance cutoff, and the median error of the rest;
    # None for regressors.
    flagged: float | None
    matched_median_error: float | None

def _folds(dataset: Dataset, scenario: str) -> list[tuple[np.ndarray, np.ndarray]]:
    # Repeats of a deck share a name, so they are held out together.
    groups = dataset.names if scenario == "deck" else dataset.families
    count = len(set(groups))
    if count < 2:
        raise ValueError(f"At least two distinct {scenario} groups are required.")
    folds = GroupKFold(min(N_FOLDS, count), shuffle=True, random_state=RANDOM_SEED)
    return list(folds.split(dataset.X, groups=groups))

def _fold_features(
    dataset: Dataset, train: np.ndarray, test: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    # Keep only numeric columns that would be known when fitting on this fold.
    size = len(dataset.columns)
    present = dataset.X[train, size:2 * size].any(axis=0)
    keep = np.concatenate((present, present, [True]))
    return dataset.X[train][:, keep], dataset.X[test][:, keep]

def out_of_fold_nearest(dataset: Dataset, distance: str, resource: int) -> np.ndarray:
    """Distance from each run to its nearest run in other folds, holding out decks."""
    y = dataset.targets[:, resource]
    nearest_distances = np.zeros(len(y))
    for train, test in _folds(dataset, "deck"):
        X_train, X_test = _fold_features(dataset, train, test)
        matrix = DISTANCES[distance]().fit(X_train, y[train]).pairwise(X_test, X_train)
        nearest_distances[test] = matrix.min(axis=1)
    return nearest_distances

def _cross_validate(dataset: Dataset, scenario: str, resource: int):
    """
    Out-of-fold log-target predictions per method, plus nearest distances for
    neighbor methods.
    """
    y = dataset.targets[:, resource]
    predictions: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(len(y)))
    nearest_distances: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(len(y)))

    for train, test in _folds(dataset, scenario):
        X_train, X_test = _fold_features(dataset, train, test)
        families = fit_families([dataset.families[i] for i in train], dataset.log_atoms[train], y[train])
        for name, distance_class in DISTANCES.items():
            matrix = distance_class().fit(X_train, y[train]).pairwise(X_test, X_train)
            for row, index in zip(matrix, test):
                for k in NEIGHBOR_COUNTS:
                    predictions[f"{name} k={k}"][index], _ = nearest(row, y[train], k)
                # Route to the nearest run's family and apply that family's model.
                family = dataset.families[train[np.argmin(row)]]
                predictions[f"{name} family"][index] = families[family].predict(dataset.log_atoms[index])
                for method in (*(f"{name} k={k}" for k in NEIGHBOR_COUNTS), f"{name} family"):
                    nearest_distances[method][index] = row.min()
        for name, factory in MODEL_FACTORIES.items():
            # The branch's MLP discards constant features before fitting.
            model = DummyRegressor() if name == "mlp" and not np.any(np.ptp(X_train, axis=0)) else factory()
            y_train = y[train, None] if isinstance(model, MultiOutputRegressor) else y[train]
            model.fit(X_train, y_train)
            predictions[f"regressor {name}"][test] = np.asarray(model.predict(X_test)).reshape(-1)

    return predictions, nearest_distances

def _score(method: str, relative: np.ndarray, distances: np.ndarray | None, cutoff: float | None) -> Score:
    error = np.abs(relative)
    correlation = flagged = matched_error = None
    if distances is not None:
        if np.ptp(distances) > 0 and np.ptp(error) > 0:
            correlation = float(spearmanr(distances, error).statistic)
        matched = distances <= cutoff
        flagged = float(np.mean(~matched))
        matched_error = float(np.median(error[matched])) if matched.any() else None
    return Score(
        method=method,
        median_error=float(np.median(error)),
        within_tolerance=float(np.mean(error <= TOLERANCE)),
        underestimated=float(np.mean(relative < -TOLERANCE)),
        distance_error_correlation=correlation,
        flagged=flagged,
        matched_median_error=matched_error,
    )

def evaluate(dataset: Dataset) -> dict[str, dict[str, list[Score]]]:
    """
    Scores per scenario and resource; distance cutoffs come from the
    held-out-deck scenario.
    """
    scenarios = SCENARIOS if len(set(dataset.families)) >= 2 else ("deck",)
    scores: dict[str, dict[str, list[Score]]] = {scenario: {} for scenario in scenarios}
    for resource, resource_name in enumerate(RESOURCES):
        results = {scenario: _cross_validate(dataset, scenario, resource) for scenario in scenarios}
        cutoffs = {method: np.percentile(d, CUTOFF_PERCENTILE) for method, d in results["deck"][1].items()}
        for scenario, (predictions, nearest_distances) in results.items():
            scores[scenario][resource_name] = []
            for method, predicted in predictions.items():
                absolute = from_targets(predicted, dataset.scales[:, resource])
                relative = absolute / dataset.observed[:, resource] - 1.0
                scores[scenario][resource_name].append(
                    _score(method, relative, nearest_distances.get(method), cutoffs.get(method))
                )
    return scores

def repeat_spread(dataset: Dataset) -> list[tuple[str, np.ndarray]]:
    """
    Largest relative resource difference among repeat runs of each deck: the
    measurement noise floor.
    """
    groups: dict[str, list[int]] = defaultdict(list)
    for index, name in enumerate(dataset.names):
        groups[name].append(index)
    spreads = []
    for name, indices in groups.items():
        if len(indices) < 2: continue
        runs = dataset.observed[indices]
        spreads.append((name, runs.max(axis=0) / runs.min(axis=0) - 1.0))
    return spreads

def learned_weights(dataset: Dataset, feature_names: tuple[str, ...], top: int = 10) -> dict[str, list[tuple[str, float]]]:
    """Most influential features per resource, fitted on all runs."""
    return {
        name: LearnedWeights().fit(dataset.X, dataset.targets[:, resource]).feature_weights(feature_names)[:top]
        for resource, name in enumerate(RESOURCES)
    }

def display_evaluation(dataset: Dataset) -> None:
    titles = {"deck": "new variant of a known family", "family": "unseen family"}
    results = evaluate(dataset)
    if "family" not in results:
        print("Unseen-family evaluation requires at least two families.")
    for scenario in results:
        print(f"\n================ HELD OUT: {titles[scenario]} ================")
        for resource, scores in results[scenario].items():
            print(f"\n{resource}")
            print(f"{'METHOD':<26}{'MEDIAN |ERR|':>14}{'WITHIN 20%':>12}{'UNDER >20%':>12}{'DIST~ERR ρ':>12}"
                        f"{'NO MATCH':>10}{'MATCHED ERR':>13}")
            for score in sorted(scores, key=lambda score: score.median_error):
                correlation = "" if score.distance_error_correlation is None else f"{score.distance_error_correlation:+.2f}"
                flagged = "" if score.flagged is None else f"{score.flagged:.0%}"
                matched = "" if score.matched_median_error is None else f"{score.matched_median_error:.1%}"
                print(f"{score.method:<26}{score.median_error:>14.1%}{score.within_tolerance:>12.1%}"
                            f"{score.underestimated:>12.1%}{correlation:>12}{flagged:>10}{matched:>13}")

    print("\n================ REPEAT RUNS (noise floor) ================")
    for name, difference in repeat_spread(dataset):
        spread = ", ".join(f"{resource} {value:.1%}" for resource, value in zip(RESOURCES, difference))
        print(f"{name}: {spread}")

    print("\n================ LEARNED FEATURE WEIGHTS (all runs) ================")
    for resource, weights in learned_weights(dataset, dataset.feature_names).items():
        print(f"\n{resource}")
        for name, weight in weights:
            print(f"  {weight:10.4f}  {name}")
