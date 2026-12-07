# Data collection

Scripts that run LAMMPS decks on Manzano and pull their LDMS metrics from DSOS into the committed [`data/`](../data/README.md) layout.

## 0. Setup (once)

On the cluster, from the repo root:

```bash
export SCHEDULING_ROOT=/gpfs/$USER/Scheduling   # LAMMPS builds and run dirs live here
git clone https://github.com/lammps/lammps.git $SCHEDULING_ROOT/lammps
scripts/build_lammps.sh                         # builds $SCHEDULING_ROOT/cpu_mpi_omp/install/bin/lmp
```

## 1. Plan

Add decks to `data/input-decks/lammps/` and set how each runs in `scripts/plan.yaml` (nodes, tasks, threads, walltime, repeats). Unlisted decks use `defaults`.

## 2. Submit

```bash
python3 scripts/submit.py --dry-run -p 'lj_*'   # check the sbatch commands
python3 scripts/submit.py -p 'lj_*'
```

This writes `data/manifests/manifest_<stamp>.yaml` and queues a recorder job that runs after all jobs end. `record_particles.py` adds each run's particle counts to the manifest. `record_memory.py` writes each run's `job_memory.csv` from its cgroup peak (which `run.sh` records) and `sacct`.

## 3. Query LDMS

After the recorder job finishes, on a node with `sosdb`:

```bash
python3 scripts/query.py data/manifests/manifest_<stamp>.yaml
```

To check that a schema such as `vmstat` exists and which columns it has, print what it holds for the manifest's first job: `python3 scripts/query.py <manifest> --peek vmstat`. Each metric in `query.py`'s `METRICS` names its schema and columns.

This writes per-job `ldms_metrics.csv` and `ldms_baseline.csv` (idle node memory within 600 s of the job) and merges the jobs' rows into `data/ldms/summary.csv`, replacing earlier rows for the same jobs. If particle counts were recorded later, run again with `--refresh-summary` to update only those summary rows.

## 4. Commit

Commit the new files under `data/` together with `scripts/plan.yaml`, then run `similarity evaluate` to see whether the new runs changed the results. Once the PR merges, tag the merge commit as a [dataset version](../data/README.md#versions):

```bash
git tag -s data-YYYY-MM-DD -m "<campaign>" && git push origin data-YYYY-MM-DD
```
