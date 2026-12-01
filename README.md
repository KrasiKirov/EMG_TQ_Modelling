# EMG to ankle torque

Models of the relation between lower-leg EMG and ankle torque. The Python code trains an LSTM that predicts ankle
torque from four EMG channels (GM, GL, SOL, TA) and the ankle angle. Each model is trained on a participant's first
session and tested on their second. The results are on the dashboard ([section 6](#6-dashboard)).

1. [Repository layout](#1-repository-layout)
2. [Setup](#2-setup)
3. [Recordings](#3-recordings)
4. [Running](#4-running)
5. [Results](#5-results)
6. [Dashboard](#6-dashboard)
7. [Processing reference](#7-processing-reference)

---

## 1. Repository layout

| Folder | Contents |
|---|---|
| `ML/` | Python package: recording → training data → trained LSTM → predictions. Knows nothing about experiments or result folders. |
| `EXPERIMENTS/` | Python package: runs experiments with `ML/`, saves and scores results; holds the dashboard. |
| `scripts/` | `run_study_v2.sh`: re-runs the whole study (macOS only). |
| `exp_gui/` | MATLAB App Designer GUIs and signal generators used to run the experiments. |
| `exp_model/` | Simulink real-time models (Speedgoat) of the ankle device. |
| `functions/` | MATLAB helpers (EMG envelope, multi-input models, data reading and plotting). |
| `ES_sandbox/` | MATLAB system-identification model of the EMG–torque relation. |
| `.github/workflows/` | CI (dashboard typecheck) and the dashboard's GitHub Pages deploy. |

### `ML/`

| Module | Purpose |
|---|---|
| `config.py` | Participants and their files (`SUBJECTS`), data folder, sampling rates, trims, train/validation split, training schedule (`TRAINING`), per-participant overrides |
| `preprocessing/flb_reader.py` | Reads a `.flb` recording, one `Trial` per trial |
| `preprocessing/trials.py` | Sorts trials into MVC, passive and active, and into session 1 or 2 |
| `preprocessing/emg_envelope.py` | EMG envelope: band-pass, rectify, low-pass (forward-only) |
| `preprocessing/passive_map.py` | Angle → passive torque map from relaxed holds |
| `dataset/bundle.py` | `load_subject`: one participant as 100 Hz trial records plus passive maps |
| `dataset/emg_norm.py` | Scales each EMG channel by its session-1 training maximum |
| `dataset/splits.py` | Train/validation/test split, sliding windows, whole-trial streams |
| `dataset/prepare.py` | `prepare`: runs the steps above and returns model-ready arrays |
| `dataset/check_subject.py` | Command-line check of how a recording is read |
| `models/lstm.py` | Windowed LSTM (state reset at every window) |
| `training/windowed.py` | Training and prediction for `state: reset` |
| `training/carried.py` | Training and prediction for `state: carry` (state carried through each trial; builds its own network) |
| `training/weights.py` | Hash of a model's starting weights |

### `EXPERIMENTS/`

| Path | Purpose |
|---|---|
| `pipeline/run.py` | Entry point: one spec, one participant, one seed |
| `pipeline/run_queue.py` | Many runs in parallel |
| `pipeline/settings.py`, `spec.py` | Default settings, allowed values; reading and checking a spec |
| `pipeline/fitters.py`, `outputs.py`, `provenance.py` | Trainer selection, result files, git and data hashes |
| `pipeline/common_targets.py`, `sine.py` | Study helpers: shared validation targets, sine-movement trials |
| `configs/` | One JSON spec per experiment; `TEMPLATE_reference.json` is the starting point |
| `protocol/` | Pre-registered study definitions and `deviations.json` |
| `tuning/` | The study's hyperparameter search: spec generation, selection, final specs |
| `analysis/score_spec.py` | Scores a spec per participant and seed; compares two copies of a run |
| `analysis/` (other) | Study analyses and dashboard data export (`build_dashboard.py`) |
| `dashboard_react/` | Results dashboard (React, Mantine, ECharts) and its data (`src/data/`) |
| `results_manifest.py`, `.json` | File list and SHA-256 of the stored study results; checks a copy |
| `paths.py` | All folder paths |
| `runs/` | Output of every run (created on first run; not in git) |

A run starts at `main()` in `EXPERIMENTS/pipeline/run.py`: it loads the spec, records provenance (git commit,
uncommitted changes, recording SHA-256, library versions), calls `ML.dataset.prepare.prepare`, trains with
`ML/training/windowed.py` or `carried.py` depending on `state`, and saves the predictions and a JSON summary.

## 2. Setup

Requirements: Python 3.13 and Git; Node.js 20 only to work on the dashboard. Training runs on the CPU; no GPU is
needed.

```sh
git clone <repository URL>
cd EMG_TQ_Modelling
```

macOS / Linux:

```sh
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements-lock.txt
```

Windows (PowerShell):

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-lock.txt
```

Run every command below from the repository root with the environment activated: the code is imported as packages
(`python -m ...`).

## 3. Recordings

The recordings are participant data and are not in the repository.

| Participant | File | Note |
|---|---|---|
| IES | `IES_081024.flb` | `IES01` channel order |
| YES | `YES_281124.flb` | |
| EG | `EG_121224.flb` | |
| CH | `CH_151224.flb` | |
| JM | `JM_140325.flb` | |
| HM | `HM_110425.flb` | `IES01` channel order |
| KDN | `KDN_091126.flb` | new subject |
| KLL | `KLL_131126.flb` | new subject |

Place the files in `data/subjects/`, or point `EMG_DATA_DIR` to their folder:

```sh
export EMG_DATA_DIR=/path/to/recordings          # macOS / Linux
$env:EMG_DATA_DIR = "D:\path\to\recordings"      # Windows PowerShell
```

Check that a recording is read correctly (channels, trial types, sessions, passive torque, EMG):

```sh
python -m ML.dataset.check_subject JM
```

It ends with `load_subject: OK, 16 active trials`. IES prints one expected `WARNING` (its session-1 trials carry no
session label and are assigned to session 1).

### Adding a participant

1. Place the `.flb` file in `data/subjects/` and inspect it:

   ```sh
   python -m ML.dataset.check_subject --file data/subjects/ID_ddmmyy.flb
   ```

2. Register it in `SUBJECTS` in `ML/config.py` as `'ID': ('ID_ddmmyy.flb', 'default')`.
3. **Channels.** The recordings name their channels in the file header (`Position, Torque, TA EMG, MG EMG, Sol EMG,
   LG EMG`) and are read by name. Confirm that `EMG channels` lists `gm, gl, sol, ta`. Other header names are mapped
   in `_CANONICAL_NAMES` in `ML/preprocessing/flb_reader.py`. For a file without channel names, use `'IES01'`,
   which maps the channels by position in that order.
4. **Trials and sessions** come from trial comments: `mvc…` = MVC, `…passive…` = passive, anything else = active;
   `retest` = session 2, `test` or `repeat` = session 1. If comments are unreliable, list each session's trial
   numbers (1-based) in `TRIAL_OVERRIDES`.
5. **Passive torque** comes from relaxed static holds. Without usable holds, enter the per-angle values from the
   experiment sheet in `METADATA_PASSIVE` (as for IES, KDN, KLL).
6. Re-run `check_subject ID` until it shows no `WARNING`, then make a test run.

## 4. Running

Every run is written to `EXPERIMENTS/runs/<spec>/<participant>/` on your computer. Runs never change the
stored study results or the dashboard.

### One run

```sh
python -m EXPERIMENTS.pipeline.run --exp FE_A0 --subject JM --seed 10
```

| Option | Meaning |
|---|---|
| `--exp` | Spec name in `EXPERIMENTS/configs/` (without `.json`) |
| `--subject` | Participant initials |
| `--seed` | Random seed; the same seed reproduces the run |
| `--out-root DIR` | Write under `DIR/` instead of `EXPERIMENTS/runs/` |
| `--threads N` | CPU threads (default 1; more is faster but not bit-for-bit reproducible) |
| `--save-weights` | Also save the trained weights |
| `--sine` | Also predict the sine-movement trials (KDN, KLL) |

The two models kept by the study are `FE_A0` (64-unit LSTM, state carried through each trial, trained in 2 s
chunks) and `FE_cell_w50_full` (state reset at every 0.5 s window). `RP_A0` and `RP_w50` are the same models for
KDN and KLL. Each setting on the dashboard has a "How to reproduce this setting" card with its exact commands.

### Many runs

```sh
python -m EXPERIMENTS.pipeline.run_queue --exps TEMPLATE_reference --subjects IES YES EG CH JM HM --seeds 10 11 12 --workers 6
```

Runs every spec × participant × seed in parallel, one process and one thread per job; logs go to
`EXPERIMENTS/logs/`. A job replaces an earlier run of the same spec, participant and seed in `EXPERIMENTS/runs/`.
5 s and 10 s windows need several GB of memory per job, so use fewer `--workers` for them.

### A new experiment

1. Copy the template. The file name must equal `"id"`. Avoid the prefixes `TS2_`, `FE_` and `RP_`, which apply the
   registered studies' extra checks.

   ```sh
   cp EXPERIMENTS/configs/TEMPLATE_reference.json EXPERIMENTS/configs/MY_two_layers.json
   ```

2. Edit `"changes"`. Settings left out take their defaults from `BASE` in `EXPERIMENTS/pipeline/settings.py`.

   ```json
   {
     "id": "MY_two_layers",
     "title": "Carried 2 s model with 2 LSTM layers",
     "description": "Does a second layer help on session 2?",
     "tags": ["my experiments"],
     "changes": {
       "model": "lstm", "passive": "static", "state": "carry", "chunk": 200, "window": 20,
       "units": 64, "layers": 2, "dropout": 0.017, "lr": 0.00754
     }
   }
   ```

   | Setting | Values | Meaning |
   |---|---|---|
   | `model` | `"lstm"` | Model type |
   | `passive` | `"static"`, `"none"` | Target is active torque (measured − passive) or total torque |
   | `window` | integer (10 ms steps) | Input window; `20` = 0.2 s. With `carry`, the first `window − 1` samples of each trial are not scored |
   | `state` | `"reset"`, `"carry"` | LSTM state reset at every window, or carried through each trial |
   | `chunk` | integer or `null` | `carry` only: training chunk length (`200` = 2 s; `null` = `window`); keep it ≥ `window` |
   | `units`, `layers` | integers | LSTM units per layer and number of layers |
   | `dropout` | 0 to 1 | Dropout after each LSTM layer |
   | `lr` | number or `null` | Learning rate (default 0.003) |
   | `batch` | integer or `null` | `reset` only: batch size (default 64) |

   Only `model`, `passive` and `state` are validated; numeric values are not.

3. Test one run, then run all participants:

   ```sh
   python -m EXPERIMENTS.pipeline.run --exp MY_two_layers --subject JM --seed 0
   python -m EXPERIMENTS.pipeline.run_queue --exps MY_two_layers --subjects IES YES EG CH JM HM KDN KLL --seeds 10 11 12 --workers 6
   ```

4. Score it (see [Scoring](#scoring)):

   ```sh
   python -m EXPERIMENTS.analysis.score_spec MY_two_layers
   ```

## 5. Results

Each run writes its files to `EXPERIMENTS/runs/<spec>/<participant>/`:

| File | Contents |
|---|---|
| `seed<k>.json` | Settings, training history, timing, provenance |
| `seed<k>.npz` | Session-2 predictions: `y_pred`, `y_own_target` (Nm), `trial`, `angle` (rad), `t` (s), `session` |
| `seed<k>_val.npz` | Session-1 validation predictions: `y`, `y_pred`, `trial`, `last`, `angle`, `t`, `session`, `common` |
| `seed<k>_sine.npz` | With `--sine`: sine-trial predictions, targets, position and torque |
| `seed<k>.weights.h5` | With `--save-weights`: trained weights |

Commit before making runs you want to keep: each run records the commit and flags uncommitted code with
`git_dirty: true`.

### Scoring

```sh
python -m EXPERIMENTS.analysis.score_spec FE_A0
```

For each participant this prints R², MAE (Nm) and nMAE (MAE divided by the 99th percentile of |target|): the mean
over session-2 positions per seed (median for R²), then the median over seeds. The `all` row is the median over
participants. These are the numbers the dashboard shows (the dashboard's `FE_A0` also includes seeds 10–12, which
are the runs of `FE_cell_carry_2s`). `--root DIR` scores runs under another folder; `--csv scores.csv` writes one
row per participant, seed and position.

Example, the study's runs of `FE_A0` (seeds 13–19):

```text
person  seeds        pos      R²  MAE Nm    nMAE
CH      13-19          8   0.983    1.39   0.023
EG      13-19          8   0.972    1.08   0.039
HM      13-19          8   0.937    0.69   0.058
IES     13-19          8   0.963    0.97   0.044
JM      13-19          8   0.926    0.35   0.048
YES     13-19          8   0.973    1.01   0.031
all     (6 people)         0.967    0.99   0.042
```

To check an installation, run a setting with the commands from its card on the dashboard, score it, and compare
with the dashboard. With one thread and the package versions in `requirements-lock.txt`, a run repeats exactly.

### Stored study results

The study's own runs (1.4 GB) are not in the repository and are not needed to use it. They are kept in
`EXPERIMENTS/results_v2/` (tuning, final runs, window sweep), `results_rep/` (KDN, KLL) and `results_sine/` (their
sine trials). No run writes to these folders. They are needed only to rebuild the dashboard's data or to compare a
re-run with the stored predictions exactly:

```sh
python -m EXPERIMENTS.results_manifest check                       # verify a copy: complete: 6074 files
python -m EXPERIMENTS.analysis.score_spec FE_A0 --compare-root EXPERIMENTS/results_v2
```

## 6. Dashboard

Four tabs: Hyperparameter tuning (session 1), Window length (session 2), New subjects (KDN and KLL, including sine
trials) and Torque prediction results (measured vs predicted torque for the two kept models). It is a fixed record
of the study: its data files in `EXPERIMENTS/dashboard_react/src/data/` are in git, and new runs do not change it.

The `pages` workflow publishes the page on GitHub Pages whenever the dashboard changes on `main` (a fork only
builds it). To work on it
locally:

```sh
cd EXPERIMENTS/dashboard_react
npm ci             # first time only
npm run dev        # development server, http://localhost:5173
npm run build      # self-contained dist/index.html
```

### Rebuilding its data

Only needed if the stored study results change. It needs those results and runs on macOS only:

```sh
python -m EXPERIMENTS.analysis.build_dashboard                    # all data files, then npm run build
python -m EXPERIMENTS.analysis.build_dashboard --only replication # one step; other files are left as they are
```

Steps: `study_v2_export`, `study_v2_waves`, `window_sweep`, `replication`, `raw_waves`, `sine`. To add a tab,
write an export script in `EXPERIMENTS/analysis/` that writes `src/data/<name>.json` (`raw_waves.py` is the
simplest example), add it to `STEPS` in `build_dashboard.py`, add a tab in `src/tabs/` and register it in
`src/App.tsx`.

## 7. Processing reference

Signal path for `FE_A0`:

```text
.flb recording, 1 kHz                                  preprocessing/flb_reader.py
  → trials sorted by type and session                  preprocessing/trials.py
  → EMG envelope: 30–300 Hz band-pass, rectify,        preprocessing/emg_envelope.py
    2 Hz low-pass, forward-only
  → 100 Hz; first and last 1 s of each trial dropped   dataset/bundle.py
  → EMG scaled by session-1 training maximum           dataset/emg_norm.py
  → target = measured − passive torque                 preprocessing/passive_map.py
  → session 1: first 80 % trains, rest validates;      dataset/splits.py
    session 2: test
  → LSTM, 64 units, state carried, 2 s chunks          training/carried.py
  → predicted torque (Nm) for session 2                EXPERIMENTS/pipeline/outputs.py
```

- **Inputs:** [GM, GL, SOL, TA, angle] at 100 Hz.
- **Passive torque:** looked up at each sample's angle in the map built from that session's relaxed static holds.
  IES, KDN and KLL use sheet values (`METADATA_PASSIVE`); YES uses worksheet values (`PASSIVE_TORQUE_OVERRIDES`).
- **Validation:** starts one window after the training part of each trial, so no sample is shared.
- **Training:** Nadam, MSE loss, gradient clipping (norm 1); learning rate halved after 6 epochs without
  improvement, early stopping after 15, at most 400 epochs; samples in time order (no shuffling); the best
  validation epoch is kept.
- **Reproducibility:** `--seed` fixes starting weights and dropout masks. With one thread and the locked package
  versions, a run repeats exactly. The study used seeds 10–19 for the final runs and 10–14 for the window sweep and
  the new subjects.

| Fixed setting | Location |
|---|---|
| Sampling rates, trims, split, training schedule, per-participant overrides | `ML/config.py` |
| Filter cut-offs and orders | `ML/preprocessing/emg_envelope.py` |
| Active-trial rule, device-step detection | `ML/preprocessing/trials.py` |
| Static relaxed-hold detection | `ML/preprocessing/passive_map.py` |
| Validation gap | `ML/dataset/splits.py` |
