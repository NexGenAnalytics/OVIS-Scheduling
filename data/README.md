# Data

Measured LAMMPS runs, committed as plain files. `scripts/` writes this layout and `common.loading` reads it directly.

```
input-decks/lammps/in.<problem>                     # decks
manifests/manifest_<stamp>.yaml                     # what each campaign submitted
ldms/summary.csv                                    # one row per job
ldms/<build>/<problem>/<job_id>/ldms_metrics.csv    # LDMS samples, long format
ldms/<build>/<problem>/<job_id>/ldms_baseline.csv   # idle node memory before or after the job
```

`summary.csv` columns: job and resource config from the manifest (`app`, `build`, `problem`, `nodes`, `ntasks`, `ntasks_per_node`, `omp_num_threads`, `time`, `deck_sha256`, `particle_count`, `particle_count_final`), then what the query found (`components`, `rows`, `out_csv`, `status`).

`app` names the simulation code (only `lammps` so far); `scripts/submit.py` writes it into the manifest. The loader keeps runs of its converter's app and any resource config with status `ok`, a particle count and a baseline, that were not killed at their walltime. `similarity` then keeps only the reference config (1 node, 48 tasks, 1 thread), because deck features carry no resource config.

To add runs, see [scripts/README.md](../scripts/README.md).

## Versions

A dataset version is the `main` commit that lands a campaign's runs, tagged `data-YYYY-MM-DD`. Results are compared between tags, never between untagged commits. `git tag -l 'data-*'` lists them; `data-2026-12-01` is the 219-run dataset in the top-level README.
