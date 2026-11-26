import joblib
from .Match import Match
from pathlib import Path
from .SimilarityIndex import SimilarityIndex

UNITS = {"memory": "kB", "cpu": "cores", "duration": "s"}

def load_index(path: Path) -> SimilarityIndex:
  index = joblib.load(path)
  # if index.feature_names != get_converter(index.converter).feature_names():
  #   raise ValueError("Index uses an incompatible deck feature schema. Rebuild it with 'similarity build'.")
  return index

def query(
  index: SimilarityIndex, content: str, particle_count: float, k: int
) -> dict[str, Match]:
  """
  TODO - WIP
  """



  print("TODO")

def display_nearest(
  model_path, inputdeck_path: Path, particle_count: float, k: int
) -> None:
  index: SimilarityIndex = load_index(model_path)

  inputdeck: str = inputdeck_path.read_text(encoding="utf-8")
  matches = query(index, inputdeck, particle_count, k)

  for resource, match in matches.items():
    route = f"{', '.join(match.neighbors)} (distance {match.distance:.3g}, cutoff {match.cutoff:.3g})"
    if match.matched:
      print(f"{resource:<9} predicted {match.predicted:,.1f} {UNITS[resource]}  <- {route}")
    else:
      print(f"{resource:<9} no good match  <- {route}")
