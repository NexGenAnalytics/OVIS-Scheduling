import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from common.loading import load_simulations

SUMMARY = ["job_id", "app", "build", "problem", "nodes", "ntasks", "ntasks_per_node", "omp_num_threads",
           "time", "particle_count", "status"]
METRICS = ["timestamp", "time_rel_s", "job_id", "component_id", "metric", "unit", "value"]

def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)

def write_run(root: Path, job_id: int, problem: str, last_s: float, baseline: bool = True,
              nodes: tuple[int, ...] = (7,)) -> None:
    run = root / "ldms" / "cpu_mpi_omp" / problem / str(job_id)
    # Node n uses n kB more than node 0 at every sample, so the busiest node is the last one.
    write_csv(run / "ldms_metrics.csv", METRICS, [row for offset, node in enumerate(nodes) for row in [
        [100.0, 0.0, job_id, node, "mem_anon_kb", "kB", 3000 + offset],
        [100.0, 0.0, job_id, node, "mem_shmem_kb", "kB", 500],
        [100.0 + last_s, last_s, job_id, node, "mem_anon_kb", "kB", 5000 + offset],
        [100.0 + last_s, last_s, job_id, node, "mem_shmem_kb", "kB", 1000],
        [100.0 + last_s, last_s, job_id, node, "cpu_cores_used", "cores", 47.5],
    ]])
    if baseline:
        write_csv(run / "ldms_baseline.csv", ["job_id", "component_id", "metric", "unit", "value", "samples"], [
            row for node in nodes for row in [
                [job_id, node, "mem_anon_kb", "kB", 800, 10],
                [job_id, node, "mem_shmem_kb", "kB", 200, 10],
            ]])

class TestLoadSimulations(unittest.TestCase):
    """Every app reads runs through this loader, so its filters and memory target are a shared contract."""

    def test_loads_finished_runs_of_any_config_with_baseline(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "input-decks" / "lammps").mkdir(parents=True)
            (root / "input-decks" / "lammps" / "in.lj").write_text("units lj\nrun 100\n")
            write_csv(root / "ldms" / "summary.csv", SUMMARY, [
                [1, "lammps", "cpu_mpi_omp", "lj", 1, 48, 48, 1, "01:00:00", 32000, "ok"],
                [2, "lammps", "cpu_mpi_omp", "lj", 1, 48, 48, 1, "01:00:00", 32000, "no_data"],
                [3, "lammps", "cpu_mpi_omp", "lj", 1, 24, 24, 1, "01:00:00", 32000, "ok"],
                [4, "lammps", "cpu_mpi_omp", "lj", 1, 48, 48, 1, "01:00:00", "", "ok"],
                [5, "lammps", "cpu_mpi_omp", "lj", 1, 48, 48, 1, "01:00:00", 32000, "ok"],
                [6, "lammps", "cpu_mpi_omp", "lj", 1, 48, 48, 1, "00:10:00", 32000, "ok"],
                [7, "lammps", "cpu_mpi_omp", "lj", 2, 96, 48, 1, "01:00:00", 32000, "ok"],
                [8, "gromacs", "cpu_mpi_omp", "lj", 1, 48, 48, 1, "01:00:00", 32000, "ok"],
            ])
            write_run(root, 1, "lj", 120.0)
            write_run(root, 3, "lj", 120.0)
            write_run(root, 5, "lj", 120.0, baseline=False)
            write_run(root, 6, "lj", 590.0)
            write_run(root, 7, "lj", 120.0, nodes=(7, 8))
            write_run(root, 8, "lj", 120.0)

            simulations = {simulation.id: simulation for simulation in load_simulations(root)}

        self.assertEqual(sorted(simulations), [1, 3, 7])
        self.assertEqual((simulations[3].nodes, simulations[3].ntasks, simulations[3].omp_num_threads), (1, 24, 1))
        self.assertEqual((simulations[7].nodes, simulations[7].ntasks), (2, 96))
        self.assertEqual(simulations[7].maxmemory, 6001 - 1000)  # busiest single node, not the sum over nodes
        simulation = simulations[1]
        self.assertEqual(simulation.maxmemory, 6000 - 1000)  # peak anon+shmem minus idle anon+shmem
        self.assertEqual(simulation.maxcpu, 47.5)
        self.assertEqual(simulation.totaltime, 120)
        self.assertEqual(simulation.particlecount, 32000.0)
        self.assertEqual([feature.command for feature in simulation.inputdeck], ["units", "run"])
