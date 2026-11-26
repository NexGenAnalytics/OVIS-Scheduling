# NGA-OVIS

`NexGen Analytics` work for Sandia `Open-source Varnish Information System`.

## Commands

### Setup and end working session

```bash
python3 -m venv .venv
source .venv/bin/activate # for Linux and Mac
.\.venv\Scripts\activate # for Windows
(.venv) pip install -r requirements.txt

# ... work here (see Work session) ...

(.venv) deactivate
```

### Setup data

See [this README](./data/README.md).

### Converters

You can precise the converter with: `--converter [name]`.
List of current converters: `lammps`.
You can do it for `predicter`, `similarity` and `visualizer` apps.
Example: `(.venv) predicter --converter [name] {rest of the command}`.
By default the converter is `lammps`.

### Work session

```bash
(.venv) database --list
# No jobs found.
# or
# [for each jobs] { Job( ... ) }

(.venv) database --getid [X]
# Job not found.
# or
# Job( ... )

(.venv) hasher
# WIP

(.venv) predicter --train data/
# Training neural network, save best model, display graphs.

(.venv) predicter --predict [path]
# Use best model to make a prediction.
# predicter --predict data/lammps_input_decks/in.binary_lj_032k_150k

(.venv) scheduler
# WIP
# List some code to update: starting with '_'.

(.venv) similarity build --simu [path] --distance [name]
# Build the index once.
# similarity build --simu data/ --distance learned_weights
# similarity build --simu data/ --distance forest

(.venv) similarity evaluate --simu [path]
# Measures accuracy, standalone benchmark.
# similarity evaluate --simu data/

(.venv) similarity nearest --input [path] --particle-count [m] --k [n]
# Predicts for one deck.
# similarity nearest --input data/lammps_input_decks/in.lj_base_256k_160k --particle-count 256000 --k 3

(.venv) visualizer --hmemory
# Max memory histogram.

(.venv) visualizer --hcpu
# Max CPU histogram.

(.venv) visualizer --file [path]
# Display graph.
# visualizer --file coul_grid_131k_080k_acc1e3_order7/10903766/ldms_metrics.csv

(.venv) visualizer --x [variable_name]
# Plot an input variable against max memory.
# visualizer --x nsteps
# visualizer --x nx
# visualizer --x rho

(.venv) visualizer --xy [var_1] [var_2]
# Display graph between features.
# visualizer --xy nx particlecount
# visualizer --xy nsteps temp

(.venv) visualizer --correlation
```

## Architecture

- `apps` are in orange.
- `apps work in progress` are in green.

```mermaid
flowchart TB

  A["LAMMPS inputs+results"]
  B["Visualizer"]:::apps
  C["Database"]:::apps

  E["Common"]:::apps
  F["Predicter"]:::apps
  G["Plots"]
  H["db.sqlite3"]
  I["Models"]
  J["Predictions"]
  K["Hasher"]:::wip
  L["Scheduler"]:::wip
  M["LAMMPS inputs"]
  N["Similarity"]:::apps

  A --> B --> |create| G
  B --> |use| E
  F --> |use| E
  A --> F <--> |train / use| I
  M --> K --> |store hash| C
  A --> C --> |store| H
  F --> |use Models to create| J
  F <--> |find nearer hash| C
  F --> |use| K
  M --> L

  classDef apps fill:#FFA400
  classDef table fill:#02BAF7
  classDef wip fill:#0DD63C
```


## TODO
- only one function to save and load models please
- only one function to load `saved = joblib.load(model_path)`
