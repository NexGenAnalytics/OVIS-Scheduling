import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from common.loading import load_simulations

SUMMARY = ["job_id", "build", "problem", "nodes", "ntasks", "ntasks_per_node", "omp_num_threads",
           "time", "particle_count", "status"]
METRICS = ["timestamp", "time_rel_s", "job_id", "component_id", "metric", "unit", "value"]

def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)

def write_run(root: Path, job_id: int, problem: str, last_s: float, baseline: bool = True) -> None:
    run = root / "ldms" / "cpu_mpi_omp" / problem / str(job_id)
    write_csv(run / "ldms_metrics.csv", METRICS, [
        [100.0, 0.0, job_id, 7, "mem_anon_kb", "kB", 3000],
        [100.0, 0.0, job_id, 7, "mem_shmem_kb", "kB", 500],
        [100.0 + last_s, last_s, job_id, 7, "mem_anon_kb", "kB", 5000],
        [100.0 + last_s, last_s, job_id, 7, "mem_shmem_kb", "kB", 1000],
        [100.0 + last_s, last_s, job_id, 7, "cpu_cores_used", "cores", 47.5],
    ])
    if baseline:
        write_csv(run / "ldms_baseline.csv", ["job_id", "component_id", "metric", "unit", "value", "samples"], [
            [job_id, 7, "mem_anon_kb", "kB", 800, 10],
            [job_id, 7, "mem_shmem_kb", "kB", 200, 10],
        ])

class TestLoadSimulations(unittest.TestCase):
    """Every app reads runs through this loader, so its filters and memory target are a shared contract."""

    def test_loads_finished_reference_runs_with_baseline(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "input-decks" / "lammps").mkdir(parents=True)
            (root / "input-decks" / "lammps" / "in.lj").write_text("units lj\nrun 100\n")
            write_csv(root / "ldms" / "summary.csv", SUMMARY, [
                [1, "cpu_mpi_omp", "lj", 1, 48, 48, 1, "01:00:00", 32000, "ok"],
                [2, "cpu_mpi_omp", "lj", 1, 48, 48, 1, "01:00:00", 32000, "no_data"],
                [3, "cpu_mpi_omp", "lj", 1, 24, 24, 1, "01:00:00", 32000, "ok"],
                [4, "cpu_mpi_omp", "lj", 1, 48, 48, 1, "01:00:00", "", "ok"],
                [5, "cpu_mpi_omp", "lj", 1, 48, 48, 1, "01:00:00", 32000, "ok"],
                [6, "cpu_mpi_omp", "lj", 1, 48, 48, 1, "00:10:00", 32000, "ok"],
            ])
            write_run(root, 1, "lj", 120.0)
            write_run(root, 5, "lj", 120.0, baseline=False)
            write_run(root, 6, "lj", 590.0)

            simulations = load_simulations(root)

        self.assertEqual([simulation.id for simulation in simulations], [1])
        simulation = simulations[0]
        self.assertEqual(simulation.maxmemory, 6000 - 1000)  # peak anon+shmem minus idle anon+shmem
        self.assertEqual(simulation.maxcpu, 47.5)
        self.assertEqual(simulation.totaltime, 120)
        self.assertEqual(simulation.particlecount, 32000.0)
        self.assertEqual([feature.command for feature in simulation.inputdeck], ["units", "run"])
