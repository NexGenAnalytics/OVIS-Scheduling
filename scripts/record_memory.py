#!/usr/bin/env python3

"""Write each job's non-LDMS memory measures to job_memory.csv, as references to check LDMS against (#53)."""

import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path

import yaml

LDMS_DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "ldms"
COLUMNS = ["job_id", "source", "measure", "scope", "value_kb"]
UNITS_KB = {"": 1 / 1024, "K": 1, "M": 1024, "G": 1024 ** 2, "T": 1024 ** 3}
TRES_MEM = re.compile(r"(?:^|,)mem=([^,]+)")


def size_kb(text):
    """Slurm size such as 1234K or 1.5G as kB; bare numbers are bytes."""
    number, unit = re.fullmatch(r"([\d.]+)([KMGT]?)", text.strip()).groups()
    return float(number) * UNITS_KB[unit]


def cgroup_rows(job_id, path):
    """Each node's job cgroup peak, as run.sh wrote it."""
    rows = []
    for line in path.read_text().splitlines():
        host, value = line.split()
        if value != "missing":
            rows.append([job_id, "cgroup", "peak", host, int(value) / 1024])
    return rows


def sacct_rows(job_id, output):
    """MaxRSS (largest task) and TRESUsageInTot mem (sum of task peaks) of every step."""
    rows = []
    for line in output.splitlines():
        step, max_rss, tres_tot = line.split("|")
        if max_rss:
            rows.append([job_id, "sacct", "max_rss", step, size_kb(max_rss)])
        tot = TRES_MEM.search(tres_tot)
        if tot:
            rows.append([job_id, "sacct", "tot_rss", step, size_kb(tot.group(1))])
    return rows


def sacct(job_id):
    cmd = ["sacct", "-j", str(job_id), "-n", "-P", "--format=JobID,MaxRSS,TRESUsageInTot"]
    return subprocess.run(cmd, check=True, stdout=subprocess.PIPE, universal_newlines=True).stdout


def record(manifest_path, data_dir):
    jobs = yaml.safe_load(manifest_path.read_text())["jobs"]
    for job_id, job in jobs.items():
        peak = Path(job["run_dir"]) / "cgroup_peak.txt" if job.get("run_dir") else None
        rows = cgroup_rows(job_id, peak) if peak and peak.exists() else []
        rows += sacct_rows(job_id, sacct(job_id))
        out = data_dir / job["build"] / job["problem"] / str(job_id) / "job_memory.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="") as file:
            csv.writer(file).writerows([COLUMNS, *rows])
        print(f"  {job_id} {job['problem']}: {len(rows)} rows -> {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", nargs="+", type=Path)
    parser.add_argument("--data-dir", type=Path, default=LDMS_DATA_DIR)
    args = parser.parse_args()
    for path in args.manifests:
        if not path.exists():
            sys.exit(f"Missing manifest: {path}")
        record(path, args.data_dir)


if __name__ == "__main__":
    main()
