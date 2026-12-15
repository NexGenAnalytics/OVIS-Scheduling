from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.stats import spearmanr
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import GroupKFold

from .dataset import Dataset
from .distances import DISTANCES, ForestProximity, LearnedWeights, nearest
from .profile import RESOURCES, from_targets
from .regressors import MODEL_FACTORIES, RANDOM_SEED

N_FOLDS = 10
NEIGHBOR_COUNTS = (1, 3)
TOLERANCE = 0.20
SCENARIOS = ("deck", "family")
CUTOFF_PERCENTILE = 90

@dataclass(frozen=True)
class Score:
    method: str
    median_error: float
    within_tolerance: float
    underestimated: float
    distance_error_correlation: float | None
    flagged: float | None
    matched_median_error: float | None

def _folds(X: np.ndarray, groups: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    count = len(set(groups))
    if count < 2:
        raise ValueError("At least two distinct groups are required for cross-validation.")
    folds = GroupKFold(min(N_FOLDS, count), shuffle=True, random_state=RANDOM_SEED)
    return list(folds.split(X, groups=groups))

def distance_cutoff(X: np.ndarray, y: np.ndarray, names: np.ndarray, distance: str) -> float:
    """Learn the cutoff by holding out all repeats of each training deck together."""
    nearest_distances = np.zeros(len(y))
    for train, test in _folds(X, names):
        matrix = DISTANCES[distance]().fit(X[train], y[train]).pairwise(X[test], X[train])
        nearest_distances[test] = matrix.min(axis=1)
    return float(np.percentile(nearest_distances, CUTOFF_PERCENTILE))

def _cross_validate(dataset: Dataset, scenario: str, resource: int) -> list[Score]:
    names = np.asarray(dataset.names)
    groups = names if scenario == "deck" else np.asarray(dataset.families)
    y = dataset.targets[:, resource]
    predictions: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(len(y)))
    distances = defaultdict(lambda: np.zeros(len(y)))
    matched = defaultdict(lambda: np.zeros(len(y), dtype=bool))

    for train, test in _folds(dataset.X, groups):
        X_train, X_test = dataset.X[train], dataset.X[test]
        train_names, y_train = names[train], y[train]
        can_fit_cutoff = len(set(train_names)) > 1
        for name, distance_class in DISTANCES.items():
            distance = distance_class().fit(X_train, y_train)
            # Use the same trees for proximity and regression as the saved index does.
            if isinstance(distance, ForestProximity):
                predictions["regressor extra_trees"][test] = distance.forest_.predict(X_test)
            matrix = distance.pairwise(X_test, X_train)
            nearest_distances = matrix.min(axis=1)
            # A single training deck cannot establish a cutoff.
            usable = can_fit_cutoff and nearest_distances <= distance_cutoff(X_train, y_train, train_names, name)
            for k in NEIGHBOR_COUNTS:
                method = f"{name} k={k}"
                distances[method][test] = nearest_distances
                matched[method][test] = usable
                predictions[method][test] = [nearest(row, y_train, k)[0] for row in matrix]
        for name, factory in MODEL_FACTORIES.items():
            # The MLP's VarianceThreshold rejects a fold where every feature is constant.
            model = DummyRegressor() if name == "mlp" and not np.any(np.ptp(X_train, axis=0)) else factory()
            predictions[f"regressor {name}"][test] = model.fit(X_train, y_train).predict(X_test)

    primary = "forest k=3"
    chain = f"{primary} + extra_trees"
    predictions[chain] = np.where(matched[primary], predictions[primary], predictions["regressor extra_trees"])
    distances[chain] = distances[primary]
    matched[chain] = matched[primary]
    scores = []
    for method, predicted in predictions.items():
        absolute = from_targets(predicted, dataset.scales[:, resource])
        relative = absolute / dataset.observed[:, resource] - 1.0
        scores.append(_score(method, relative, distances.get(method), matched.get(method)))
    return scores

def _score(method: str, relative: np.ndarray, distances: np.ndarray | None, matched: np.ndarray | None) -> Score:
    error = np.abs(relative)
    correlation = flagged = matched_error = None
    if distances is not None and matched is not None:
        if np.ptp(distances) > 0 and np.ptp(error) > 0:
            correlation = float(spearmanr(distances, error).statistic)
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
    """Score each scenario with cutoffs fitted inside the training folds."""
    scenarios = SCENARIOS if len(set(dataset.families)) >= 2 else ("deck",)
    return {
        scenario: {
            name: _cross_validate(dataset, scenario, resource)
            for resource, name in enumerate(RESOURCES)
        }
        for scenario in scenarios
    }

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
        if len(indices) < 2:
            continue
        runs = dataset.observed[indices]
        spreads.append((name, runs.max(axis=0) / runs.min(axis=0) - 1.0))
    return spreads

def learned_weights(dataset: Dataset, top: int = 10) -> dict[str, list[tuple[str, float]]]:
    """Most influential features per resource, fitted on all runs."""
    return {
        name: LearnedWeights().fit(dataset.X, dataset.targets[:, resource]).feature_weights(dataset.feature_names)[:top]
        for resource, name in enumerate(RESOURCES)
    }

def display_evaluation(dataset: Dataset) -> None:
    titles = {"deck": "new variant of a known family", "family": "unseen family"}
    results = evaluate(dataset)
    print("NO MATCH is the fallback rate for forest k=3 + extra_trees.")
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
    for resource, weights in learned_weights(dataset).items():
        print(f"\n{resource}")
        for name, weight in weights:
            print(f"  {weight:10.4f}  {name}")
