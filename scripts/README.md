# Data collection

Scripts that run LAMMPS decks on Manzano and pull their LDMS metrics from DSOS. They read and write the layout used inside `data/ldms_data_vN.zip`:

```
data/input-decks/lammps/in.<problem>                 # decks
data/manifests/manifest_<stamp>.yaml                 # what was submitted
data/ldms/summary.csv                                # one row per job
data/ldms/<build>/<problem>/<job_id>/ldms_metrics.csv
data/ldms/<build>/<problem>/<job_id>/ldms_baseline.csv
```

## 0. Setup (once)

On the cluster, from the repo root:

```bash
export SCHEDULING_ROOT=/gpfs/$USER/Scheduling   # LAMMPS builds and run dirs live here
git clone https://github.com/lammps/lammps.git $SCHEDULING_ROOT/lammps
scripts/build_lammps.sh                         # builds $SCHEDULING_ROOT/cpu_mpi_omp/install/bin/lmp
unzip -n data/ldms_data_vN.zip                  # latest drop; populates data/
```

## 1. Plan

Add decks to `data/input-decks/lammps/` and set how each runs in `scripts/plan.yaml` (nodes, tasks, threads, walltime, repeats). Unlisted decks use `defaults`.

## 2. Submit

```bash
python3 scripts/submit.py --dry-run -p 'lj_*'   # check the sbatch commands
python3 scripts/submit.py -p 'lj_*'
```

This writes `data/manifests/manifest_<stamp>.yaml` and queues `record_particles.py`, which adds each run's particle counts to the manifest after all jobs end.

## 3. Query LDMS

After the recorder job finishes, on a node with `sosdb`:

```bash
python3 scripts/query.py data/manifests/manifest_<stamp>.yaml
```

This writes per-job `ldms_metrics.csv` and `ldms_baseline.csv` (idle node memory within 600 s of the job) plus `data/ldms/summary_<stamp>.csv`. If particle counts were recorded later, run again with `--refresh-summary` to update only the summary.

## 4. Package a drop

```bash
{ cat data/ldms/summary.csv; tail -n +2 data/ldms/summary_<stamp>.csv; } > summary.tmp && mv summary.tmp data/ldms/summary.csv
rm data/ldms/summary_<stamp>.csv
zip -qr data/ldms_data_vN+1.zip data/input-decks data/manifests data/ldms
```

Add a row for the new archive to the table in [`data/README.md`](../data/README.md), and commit the zip and `scripts/plan.yaml`.
