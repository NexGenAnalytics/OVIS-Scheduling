

# def repeat_spread(dataset: Dataset) -> list[tuple[str, np.ndarray]]:

# def learned_weights(dataset: Dataset, feature_names: tuple[str, ...], top: int = 10) -> dict[str, list[tuple[str, float]]]:


def display_evaluation(path: str) -> None:
  simulations = load_simulations(path)


  print("--- TODO ---")
  dataset = build_dataset(simulations)

  titles = {"deck": "new variant of a known family", "family": "unseen family"}


  """ --- ORIGINAL ---
  dataset, converter = _load_dataset(args)

  titles = {"deck": "new variant of a known family", "family": "unseen family"}
  results = evaluate(dataset)
  for scenario in SCENARIOS:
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
  for resource, weights in learned_weights(dataset, converter.feature_names()).items():
    print(f"\n{resource}")
    for name, weight in weights:
      print(f"  {weight:10.4f}  {name}")
  """
