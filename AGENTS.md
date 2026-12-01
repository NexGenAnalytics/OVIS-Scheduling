# OVIS Scheduling

NexGen Analytics work for Sandia's OVIS/LDMS. The goal is a scheduler that predicts a job's peak memory, CPU and duration when it is submitted, then places it on a node, co-locating jobs only when their combined memory stays under the node limit. The project is a prototype with no production users.

## How to work

- **Ask, don't assume.** If a request is vague or can be read more than one way, ask before writing code. If you can't ask, take the narrowest reading and list your assumptions in your summary or PR description.
- **Fix the root cause.** Trace a bad value back to where it first goes wrong and fix it there. If the real fix is out of scope, say so instead of working around it.
- **Read before you write.** Follow the data through callers and callees. Look for an existing helper in `common` before adding one.
- **Keep it simple.** No abstractions or options with a single caller, no code for features we don't have, no backward-compatibility shims.
- **Stay in scope.** Do what the issue asks. Mention unrelated problems instead of fixing them.
- **Write lean code.** Short functions, shallow nesting, clear names. Comments are single lines that say why, never what. Don't hide errors behind catch-alls. Delete code your change leaves dead.
- **Test contracts only.** Add `unittest` tests only for contracts other code relies on: dataset loading, the `Prediction` interface, simulator inputs. Otherwise verify by running the CLI or script. Keep existing tests passing.
- **Show your evidence.** When you finish, say what you ran, what it printed, and what you didn't verify.

## Project context

The roadmap, who owns what, and the order of work are in the pinned issue #68.

- **Prediction:** a similarity index (`apps/similarity`, `forest k=3`) predicts from the most similar measured runs and beats the MLP regressor. Memory is accurate. Duration is not, because repeat runs of one deck differ by up to 100%.
- **The costly error is underestimating memory**, because that causes an OOM kill. Report the share of runs underestimated by more than 20% alongside median error.
- **Memory target:** per-node peak of `mem_anon_kb + mem_shmem_kb` minus that node's idle baseline (`ldms_baseline.csv`). Raw `mem_active_kb` is a different measure; don't compare results across the two.
- **Data covers one configuration:** LAMMPS only, 1 node, 48 tasks, 1 thread, run on exclusive nodes. LDMS memory is node-level, so it can't be split between co-located jobs.
- **Features** are parsed statically from the input deck (`DeckConcepts` in `common`). The parser does not interpret `include`, loops or `if`/`jump`.

Contracts between workstreams. Change them only with the issue that owns them:

- **Dataset drops** (#48): versioned `data/ldms_data_vN.zip` files that load with no code changes.
- **Prediction** (#49): `predict(job) -> Prediction`. The scheduler packs on `mem_upper`.
- **Simulator** (#63): job stream, node inventory and co-location model in; JSON timeline out.

Outputs must be JSON-serializable, because Overseer (a visualization tool in a separate repository) reads them.

## Layout

- `apps/<name>/src/<name>/cli.py`: entry point of each app, installed in editable mode by `requirements.txt`.
  - `common`: deck parsing, converters, run loading.
  - `similarity`: the nearest-run index and its evaluation.
  - `predicter`: regressors (MLP and others).
  - `scheduler`: placement prototypes. Files prefixed `_` are drafts.
  - `database`, `hasher`, `visualizer`: storage, deck hashing, plots.
- `scripts/`: cluster data collection. See `scripts/README.md`.
- `data/`: dataset zips and `data/README.md`. Unzipped folders under `data/` are gitignored.

**Layout gotcha:** the zips and `scripts/` use `data/input-decks/lammps` and `data/ldms/<build>/...`, but the apps read `lammps_input_decks/` and `lammps_results/`. See `data/README.md` until #48 unifies them.

## Commands

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
python -m unittest discover apps/<app>/tests   # what CI runs, per app, on Python 3.13
similarity evaluate --simu data/                # cross-validated accuracy of every method
python3 scripts/submit.py --dry-run             # print sbatch commands without submitting
```

## Cluster

Never run anything that acts on the Sandia cluster: `sbatch`, `scripts/submit.py` without `--dry-run`, `scripts/query.py` against DSOS, or `scripts/build_lammps.sh`. People with cluster access run those. You may write and edit the scripts and dry-run them locally.

## Style, git and PRs

- New Python uses 4-space indentation. Don't reformat existing 2-space files outside a dedicated cleanup issue.
- Branch `<issue>-<slug>` off `main`. PRs target `main`.
- Commit messages and PR titles start with the issue: `#47: Merge data-collection scripts`. Commits are signed.
- Every file ends with a newline.
