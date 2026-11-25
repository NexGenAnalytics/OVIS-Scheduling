from common.converters import CONVERTERS
from .Dataset import Dataset
from common.loading import load_simulations
from common.Simulation import Simulation
from .SimilarityIndex import SimilarityIndex

def build_dataset(simulations: list[Simulation], converter = CONVERTERS["lammps"]) -> Dataset:
  """
  measured = [(simulation, measure(simulation)) for simulation in simulations]
  measured = [(simulation, observed) for simulation, observed in measured if observed is not None]
  print(f"- Measurable {len(measured)} of {len(simulations)} simulations (others lack memory/CPU metrics or baseline)")
  return Dataset(
    names=[s.name for s, _ in measured],
    families=[family_of(s.name) for s, _ in measured],
    X=np.asarray([converter.featurize(s.inputdeck, s.particlecount) for s, _ in measured], dtype=float),
    particle_counts=np.asarray([s.particlecount for s, _ in measured], dtype=float),
    observed=np.asarray([observed for _, observed in measured], dtype=float),
    scales=np.asarray([resource_scales(converter, s.inputdeck, s.particlecount) for s, _ in measured], dtype=float),
  )
  """
  print("TO IMPLEMENT - build_dataset")
  return []

def build_index(dataset: Dataset, distance: str) -> SimilarityIndex:
  fitted, cutoffs = {}, {}
  """
  for resource, name in enumerate(RESOURCES):
    fitted[name] = DISTANCES[distance]().fit(dataset.X, dataset.targets[:, resource])
    cutoffs[name] = float(np.percentile(out_of_fold_nearest(dataset, distance, resource), CUTOFF_PERCENTILE))
  return SimilarityIndex(converter, get_converter(converter).feature_names(), dataset, distance, fitted, cutoffs)
  """
  print("TO IMPLEMENT - build_index")

def save_index(index: SimilarityIndex, path: Path) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  joblib.dump(index, path)

def build_index_main(path, simu, distance):
  simulations: list[Simulation] = load_simulations(simu)
  # dataset = build_dataset(simulations)
  # the_index = build_index(dataset, distance)
  # save_index(the_index, path)
  # print(f"Saved {distance} index of {len(dataset.names)} runs to {path}")
  print("end")
