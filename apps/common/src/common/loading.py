from collections import defaultdict
import csv
from pathlib import Path

from .converters import CONVERTERS
from .parsing import parse_baseline
from .simulation import Simulation

CPU_METRIC = "cpu_cores_used"
# Job memory is anonymous plus shared pages above the idle node.
MEMORY_METRICS = ("mem_anon_kb", "mem_shmem_kb")
# Nodes, ntasks, ntasks_per_node, omp_num_threads of the runs we compare.
REFERENCE_CONFIGURATION = ("1", "48", "48", "1")
# Runs ending this close to their walltime were killed, so their profile is incomplete.
WALLTIME_SLACK_S = 90.0

def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))

def _node_memory(rows: list[dict[str, str]]) -> dict[tuple[int, float], float]:
    """Job memory (anon + shmem) per (node, timestamp)."""
    totals: dict[tuple[int, float], float] = defaultdict(float)
    for row in rows:
        if row["metric"] in MEMORY_METRICS:
            totals[int(row["component_id"]), float(row["timestamp"])] += float(row["value"])
    return totals

def _peak_memory(rows: list[dict[str, str]], baseline: dict[int, dict[str, float]]) -> float | None:
    """Largest memory any one node uses above its own idle baseline, or None without a full baseline."""
    totals = _node_memory(rows)
    idle = {}
    for node in {node for node, _ in totals}:
        node_baseline = baseline.get(node, {})
        if not all(metric in node_baseline for metric in MEMORY_METRICS):
            return None
        idle[node] = sum(node_baseline[metric] for metric in MEMORY_METRICS)
    if not idle:
        return None
    return max(max(total - idle[node] for (node, _), total in totals.items()), 1.0)

def _walltime_seconds(walltime: str) -> float | None:
    """Slurm [D-]HH:MM:SS as seconds."""
    if not walltime:
        return None
    days, _, clock = walltime.rpartition("-")
    hours, minutes, seconds = (int(part) for part in clock.split(":"))
    return int(days or 0) * 86400 + hours * 3600 + minutes * 60 + seconds

def _is_reference(row: dict[str, str]) -> bool:
    keys = ("nodes", "ntasks", "ntasks_per_node", "omp_num_threads")
    return tuple(row[key] for key in keys) == REFERENCE_CONFIGURATION

def load_one_simulation(path: Path):
    """CPU and per-node job memory time series of one run, for plotting."""
    rows = _read_rows(path)
    cpu = [row for row in rows if row["metric"] == CPU_METRIC]
    memory: dict[float, float] = defaultdict(float)
    for (_, timestamp), total in _node_memory(rows).items():
        memory[timestamp] = max(memory[timestamp], total)
    if not memory:
        raise ValueError(f"{path} has no {' or '.join(MEMORY_METRICS)} samples; the run predates those metrics.")
    start = min(float(row["timestamp"]) for row in rows)
    times = sorted(memory)
    return (
        [float(row["value"]) for row in cpu],
        [memory[time] for time in times],
        [float(row["time_rel_s"]) for row in cpu],
        [time - start for time in times],
    )

def load_simulations(path: Path, converter=CONVERTERS["lammps"]) -> list[Simulation]:
    """Finished reference-configuration runs that have a particle count and a memory baseline."""
    path_inputdecks = path / "input-decks" / converter.name
    rows = _read_rows(path / "ldms" / "summary.csv")

    simulations: list[Simulation] = []
    for row in rows:
        if row["status"] != "ok" or not _is_reference(row) or float(row["particle_count"] or 0) <= 0:
            continue

        path_run = path / "ldms" / row["build"] / row["problem"] / row["job_id"]
        path_baseline = path_run / "ldms_baseline.csv"
        if not path_baseline.exists():
            continue
        profile = _read_rows(path_run / "ldms_metrics.csv")
        totaltime = max(float(point["time_rel_s"]) for point in profile)
        walltime = _walltime_seconds(row["time"])
        if walltime is not None and totaltime >= walltime - WALLTIME_SLACK_S:
            continue
        memory = _peak_memory(profile, parse_baseline(path_baseline.read_text(encoding="utf-8")))
        cpu = [float(point["value"]) for point in profile if point["metric"] == CPU_METRIC]
        if memory is None or max(cpu, default=0.0) <= 0:
            continue

        deck = (path_inputdecks / f"in.{row['problem']}").read_text(encoding="utf-8")
        simulations.append(Simulation(
            id=int(row["job_id"]),
            name=row["problem"],
            maxcpu=max(cpu),
            maxmemory=memory,
            totaltime=int(totaltime),
            particlecount=float(row["particle_count"]),
            inputdeck=converter.parse(deck),
        ))

    return simulations
