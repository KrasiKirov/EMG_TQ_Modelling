# EMG to Ankle Torque

This repository models the relation between muscle activity and ankle torque. The Python code trains an
LSTM that predicts ankle torque from four surface EMG channels (GM, GL, SOL, 
TA) and the ankle angle. Each model is trained on a participant's first recording
session and tested on their second. The MATLAB code ran the experiments and holds an earlier system-identification
model.

**Results:** [study dashboard](https://krasikirov.github.io/EMG_TQ_Modelling/)

1. [Quick start](#1-quick-start)
2. [Repository layout](#2-repository-layout)
3. [Setup](#3-setup)
4. [Recordings](#4-recordings)
5. [Running experiments](#5-running-experiments)
6. [Outputs and scoring](#6-outputs-and-scoring)
7. [Dashboard](#7-dashboard)
8. [Processing reference](#8-processing-reference)
9. [Code structure](#9-code-structure)

---

## 1. Quick start

With Python 3.13 and the recordings in a local folder (macOS / Linux):

```sh
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt
export EMG_DATA_DIR=/path/to/recordings
python -m ML.dataset.check_subject JM                                 # check that a recording reads correctly
python -m EXPERIMENTS.pipeline.run --exp FE_A0 --subject JM --seed 10  # train and predict (about 10 min on a CPU)
python -m EXPERIMENTS.analysis.score_spec FE_A0                        # R², MAE and nMAE on session 2
```

## 2. Repository layout

| Folder | Contents |
|---|---|
| `ML/` | Python package: recording → training data → trained LSTM → predictions. Independent of experiments and result folders. |
| `EXPERIMENTS/` | Python package: runs experiments with `ML/`, saves and scores the results, and holds the dashboard. |
| `scripts/` | `run_study_v2.sh`: re-runs the whole study (macOS / Linux). |
| `exp_gui/` | MATLAB App Designer GUIs and signal generators used to run the experiments. |
| `exp_model/` | Simulink real-time models (Speedgoat) of the ankle device. |
| `functions/` | MATLAB helpers: EMG envelope, multi-input models, data reading and plotting. |
| `ES_sandbox/` | MATLAB system-identification model of the EMG–torque relation. |
| `.github/workflows/` | CI (dashboard type check) and the dashboard's GitHub Pages deployment. |

A run starts at `main()` in `EXPERIMENTS/pipeline/run.py`. It loads the experiment spec, records provenance (git
commit, recording SHA-256, library versions), builds the training data with
`ML.dataset.prepare.prepare`, trains with `ML/training/windowed.py` or `carried.py` depending on the `state`
setting, and saves the predictions with a JSON summary. [Section 9](#9-code-structure) describes every file.

## 3. Setup

Requirements: Python 3.13 and Git. Node.js 20 is needed only to work on the dashboard. Training runs on the CPU; no
GPU is needed.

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

Run all commands from the repository root with the environment activated; the code is imported as packages
(`python -m ...`).

## 4. Recordings

The recordings contain participant data and are not in the repository.

| Participant | File |
|---|---|
| IES | `IES_081024.flb` | 
| YES | `YES_281124.flb` | 
| EG | `EG_121224.flb` | 
| CH | `CH_151224.flb` | 
| JM | `JM_140325.flb` | 
| HM | `HM_110425.flb` | 
| KDN | `KDN_091126.flb` | 
| KLL | `KLL_131126.flb` |

Place the files in `data/subjects/`, or set `EMG_DATA_DIR` to their folder:

```sh
export EMG_DATA_DIR=/path/to/recordings          # macOS / Linux
$env:EMG_DATA_DIR = "D:\path\to\recordings"      # Windows PowerShell
```

To check that a recording is read correctly (channels, trial types, sessions, passive torque, EMG):

```sh
python -m ML.dataset.check_subject JM
```

The output ends with `load_subject: OK, 16 active trials`.

### Adding a participant

1. Place the `.flb` file in `data/subjects/` and inspect it:

   ```sh
   python -m ML.dataset.check_subject --file data/subjects/ID_ddmmyy.flb
   ```

2. Register it in `SUBJECTS` in `ML/config.py` as `'ID': ('ID_ddmmyy.flb', 'default')`.
3. **Channels.** Channels are read by the names in the file header (`Position, Torque, TA EMG, MG EMG, Sol EMG,
   LG EMG`). Confirm that the check lists `EMG channels: gm, gl, sol, ta`.
4. **Trials and sessions** are taken from the trial comments: `mvc…` is MVC, `…passive…` is passive and anything
   else is active; `retest` is session 2, `test` or `repeat` is session 1.
5. **Passive torque** is measured from relaxed static holds. Without usable holds, enter the per-angle values from
   the experiment sheet in `METADATA_PASSIVE`, as for IES, KDN and KLL.
6. Re-run `check_subject ID` until it prints no `WARNING`, then make a test run.

## 5. Running experiments

- **Spec:** a JSON file in `EXPERIMENTS/configs/` that defines one model setup.
- **Run:** trains one spec on one participant's session 1 and predicts their session 2. Results go to
  `EXPERIMENTS/runs/<spec>/<participant>/`.
- **Seed:** sets the random starting weights. The same seed reproduces a run; the study reports the median over
  several seeds.

The study kept two models, both one LSTM layer of 64 units:

| Spec | Input window | LSTM state |
|---|---|---|
| `FE_A0` | 0.2 s | Carried through each trial; trained in 2 s chunks |
| `FE_cell_w50_full` | 0.5 s | Reset at every window |

On the dashboard, each setting has a "How to reproduce this setting" card with its exact commands.

### Single run

```sh
python -m EXPERIMENTS.pipeline.run --exp FE_A0 --subject JM --seed 10
```

| Option | Meaning |
|---|---|
| `--exp` | Spec name, without `.json` |
| `--subject` | Participant initials |
| `--seed` | Random seed (default 0) |
| `--out-root DIR` | Write under `DIR/` instead of `EXPERIMENTS/runs/` |
| `--threads N` | CPU threads (default 1); more threads are faster |
| `--save-weights` | Also save the trained weights |
| `--sine` | Also predict the sine-movement trials (KDN and KLL only) |

### Batch of runs

```sh
python -m EXPERIMENTS.pipeline.run_queue --exps FE_A0 --subjects IES YES EG CH JM HM --seeds 10 11 12 --workers 6
```

Runs every combination of the listed specs, participants and seeds (here 1 × 6 × 3 = 18 runs), 6 at a time
(default 13). Logs go to `EXPERIMENTS/logs/`. A run replaces any earlier run with the same spec, participant and
seed. Windows of 5 s and longer need several GB of memory per run, so use fewer workers for them.

### New experiment

1. Copy the template. The file name must match its `"id"`.

   ```sh
   cp EXPERIMENTS/configs/TEMPLATE_reference.json EXPERIMENTS/configs/MY_two_layers.json
   ```

2. Set `"id"`, `"title"` and the settings under `"changes"`. Settings left out take their defaults from `BASE` in
   `EXPERIMENTS/pipeline/settings.py`.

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

3. Test one run, then run every participant:

   ```sh
   python -m EXPERIMENTS.pipeline.run --exp MY_two_layers --subject JM --seed 0
   python -m EXPERIMENTS.pipeline.run_queue --exps MY_two_layers --subjects IES YES EG CH JM HM KDN KLL --seeds 10 11 12 --workers 6
   ```

4. Score it and compare with `FE_A0` ([Scoring](#scoring)):

   ```sh
   python -m EXPERIMENTS.analysis.score_spec MY_two_layers
   ```

### Spec settings

| Setting | Values | Meaning |
|---|---|---|
| `model` | `"lstm"` | Model type |
| `passive` | `"static"`, `"none"` | Predict active torque (measured − passive) or total measured torque |
| `window` | integer, 10 ms steps | Input window; `20` = 0.2 s. With `carry`, the first `window − 1` samples of each trial are not scored |
| `state` | `"reset"`, `"carry"` | LSTM state reset at every window, or carried through each trial |
| `chunk` | integer or `null` | `carry` only: training chunk length (`200` = 2 s; `null` = `window`); at least `window` |
| `units`, `layers` | integers | LSTM units per layer, number of layers |
| `dropout` | 0 to 1 | Dropout after each LSTM layer |
| `lr` | number or `null` | Learning rate (default 0.003) |
| `batch` | integer or `null` | `reset` only: batch size (default 64) |

Unknown settings are rejected, and `model`, `passive` and `state` must take a listed value. Numeric values are not
checked.

## 6. Outputs and scoring

Each run writes these files to `EXPERIMENTS/runs/<spec>/<participant>/`:

| File | Contents |
|---|---|
| `seed<k>.json` | Settings, training history, timing, provenance |
| `seed<k>.npz` | Session-2 predictions: `y_pred`, `y_own_target` (Nm), `trial`, `angle` (rad), `t` (s), `session` |
| `seed<k>_val.npz` | Session-1 validation predictions: `y`, `y_pred`, `trial`, `last`, `angle`, `t`, `session`, `common` |
| `seed<k>_sine.npz` | With `--sine`: sine-trial predictions, targets, position and torque |
| `seed<k>.weights.h5` | With `--save-weights`: trained weights |

### Scoring

```sh
python -m EXPERIMENTS.analysis.score_spec FE_A0
```

For each participant, `score_spec` prints R², MAE (Nm) and nMAE (MAE divided by the 99th percentile of |target|).
Each metric is averaged over the session-2 positions per seed (median for R², mean otherwise), then the median is
taken over seeds. The `all` row is the median over participants. These are the numbers shown on the dashboard.

| Option | Meaning |
|---|---|
| `--root DIR` | Score runs under `DIR/` instead of `EXPERIMENTS/runs/` |
| `--csv FILE` | Also write one row per participant, seed and position |
| `--compare-root DIR` | Compare the predictions with a second copy of the same runs |
| `--from-s S` | Score from `S` seconds after each trial's start (default 1, as on the dashboard) |

Scores of the study's stored `FE_A0` runs (seeds 13–19), from
`python -m EXPERIMENTS.analysis.score_spec FE_A0 --root EXPERIMENTS/results_v2`:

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

The dashboard's `FE_A0` also includes seeds 10–12, which are the runs of `FE_cell_carry_2s`.

**Verifying an installation.** Run a setting with the commands from its dashboard card, score it and compare with
the dashboard. With one thread and the package versions in `requirements-lock.txt`, a run repeats exactly.

### Stored study results

The study's own runs (1.4 GB) are not in the repository and are not needed to use it. They are kept in
`EXPERIMENTS/results_v2/` (tuning, final runs, window sweep), `results_rep/` (KDN, KLL) and `results_sine/` (their
sine trials); no run writes to these folders. They are needed only to rebuild the dashboard data or to compare a
re-run with the stored predictions:

```sh
python -m EXPERIMENTS.results_manifest check                                          # prints "complete: 6074 files"
python -m EXPERIMENTS.analysis.score_spec FE_A0 --compare-root EXPERIMENTS/results_v2
```

## 7. Dashboard

The [dashboard](https://krasikirov.github.io/EMG_TQ_Modelling/) is a fixed record of the study, with four tabs:

- **Hyperparameter tuning:** session-1 validation results.
- **Window length:** session-2 results by input window.
- **New subjects:** KDN and KLL, including sine trials.
- **Torque prediction results:** measured vs predicted torque for the two kept models.

Its data files in `EXPERIMENTS/dashboard_react/src/data/` are in git, and new runs do not change them. The `pages`
workflow publishes the dashboard to GitHub Pages whenever it changes on `main`; on a fork, the workflow only builds
it. To work on it locally:

```sh
cd EXPERIMENTS/dashboard_react
npm ci             # first time only
npm run dev        # development server at http://localhost:5173
npm run build      # self-contained dist/index.html
```

### Rebuilding the data

This is needed only if the stored study results change. It requires those results and runs on macOS only:

```sh
python -m EXPERIMENTS.analysis.build_dashboard                    # all data files, then npm run build
python -m EXPERIMENTS.analysis.build_dashboard --only replication # one step; other files are left unchanged
```

The steps are `study_v2_export`, `study_v2_waves`, `window_sweep`, `replication`, `raw_waves` and `sine`;
`--no-npm` updates the data files without building. To add a tab:

1. Write an export script in `EXPERIMENTS/analysis/` that writes `src/data/<name>.json` (`raw_waves.py` is the
   simplest example).
2. Add it to `STEPS` in `build_dashboard.py`.
3. Add the tab in `src/tabs/` and register it in `src/App.tsx`.

## 8. Processing reference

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

- **Inputs:** GM, GL, SOL, TA and ankle angle at 100 Hz.
- **Passive torque:** looked up at each sample's angle in a map built from the same session's relaxed static holds.
  IES, KDN and KLL use experiment-sheet values (`METADATA_PASSIVE`); YES uses worksheet values
  (`PASSIVE_TORQUE_OVERRIDES`).
- **Validation:** starts one window after the training part of each trial, so no sample is shared.
- **Training:** Nadam optimizer, MSE loss, gradient clipping (norm 1). The learning rate is halved after 6 epochs
  without improvement; training stops early after 15, or at 400 epochs. Samples are presented in time order (no
  shuffling), and the best validation epoch is kept.
- **Reproducibility:** `--seed` fixes the starting weights and dropout masks. With one thread and the locked package
  versions, a run repeats exactly. The study used seeds 10–19 for the final runs and 10–14 for the window sweep and
  the new subjects.

| Fixed setting | Location |
|---|---|
| Sampling rates, trims, split, training schedule, per-participant overrides | `ML/config.py` |
| Filter cut-offs and orders | `ML/preprocessing/emg_envelope.py` |
| Active-trial rule, device-step detection | `ML/preprocessing/trials.py` |
| Static relaxed-hold detection | `ML/preprocessing/passive_map.py` |
| Validation gap | `ML/dataset/splits.py` |

## 9. Code structure

`ML/` and `EXPERIMENTS/` are separate Python packages. `EXPERIMENTS` imports `ML`, but `ML` never imports
`EXPERIMENTS`, so the modelling code works without the experiment framework. Entries marked (local) are created on
your computer and are not in git.

### `ML/`: from recording to predictions

One run's data passes through these files in order. `EXPERIMENTS/pipeline/run.py` calls `prepare()` and then the
trainer; every file reads its constants from `config.py`. [Section 8](#8-processing-reference) gives the values used
at each step.

```mermaid
flowchart TD
    REC[(".flb recording, 1 kHz")]

    subgraph PRE["ML/preprocessing"]
        FLB["flb_reader.py<br/>read every trial"]
        TRI["trials.py<br/>sort trials: MVC, passive, active;<br/>session 1 or 2"]
        ENV["emg_envelope.py<br/>EMG envelope"]
        PAS["passive_map.py<br/>angle → passive torque map"]
    end

    subgraph DS["ML/dataset"]
        BUN["bundle.py: load_subject()<br/>100 Hz trial records"]
        NRM["emg_norm.py<br/>EMG ÷ session-1 training maximum"]
        TGT["prepare.py: prepare()<br/>target = measured − passive torque"]
        SPL["splits.py<br/>train, validation and test data"]
    end

    subgraph TR["ML/training"]
        WIN["windowed.py + models/lstm.py<br/>state: reset"]
        CAR["carried.py<br/>state: carry"]
    end

    OUT(["Predicted ankle torque (Nm), session 2"])

    REC --> FLB --> TRI
    TRI -->|active trials| ENV --> BUN
    TRI -->|passive trials| PAS --> BUN
    BUN --> NRM --> TGT --> SPL
    SPL --> WIN --> OUT
    SPL --> CAR --> OUT
```

```text
ML/
├── config.py                   Participants and their files (SUBJECTS), data folder, sampling rates, trims,
│                               train/validation split, training schedule (TRAINING), per-participant overrides
├── preprocessing/              Raw 1 kHz recording → clean signals
│   ├── flb_reader.py           Reads a .flb file into one Trial (named columns plus metadata) per trial
│   ├── trials.py               Sorts trials into MVC, passive and active, and into session 1 or 2;
│   │                           splits passive trials into static holds
│   ├── emg_envelope.py         EMG envelope: band-pass, rectify, low-pass, all forward-only
│   └── passive_map.py          Angle → passive torque map from relaxed static holds
├── dataset/                    Clean signals → model-ready arrays
│   ├── bundle.py               load_subject: one participant as 100 Hz trial records plus passive maps
│   ├── emg_norm.py             Divides each EMG channel by its session-1 training maximum
│   ├── splits.py               Train/validation/test split, sliding windows, whole-trial streams
│   ├── prepare.py              prepare: runs the steps above for one participant
│   └── check_subject.py        Command-line check of how a recording is read
├── models/
│   └── lstm.py                 Windowed LSTM: stacked LSTM layers with dropout, one linear output (Nm)
└── training/
    ├── windowed.py             Training and prediction with the state reset at every window (state: reset)
    ├── carried.py              Training and prediction with the state carried through each trial (state: carry);
    │                           builds its own network
    └── weights.py              SHA-256 fingerprint of a model's starting weights
```

### `EXPERIMENTS/`: experiments, results and dashboard

```text
EXPERIMENTS/
├── paths.py                    Every folder path, in one place
├── configs/                    One JSON spec per experiment
│   ├── TEMPLATE_reference.json Starting point for a new experiment
│   ├── FE_A*, FE_cell_*        The study's final runs
│   ├── FE_win_*                The window-length sweep
│   └── RP_*                    The replication on KDN and KLL
├── pipeline/                   Running one experiment
│   ├── run.py                  Entry point: one spec, one participant, one seed
│   ├── run_queue.py            Many runs in parallel, one process per job
│   ├── spec.py                 Reads and checks a spec file
│   ├── settings.py             Default settings (BASE) and allowed values
│   ├── fitters.py              Chooses the trainer (windowed or carried) for a run
│   ├── outputs.py              Writes the result files (section 6)
│   ├── provenance.py           Records the git commit, recording hashes and versions
│   ├── common_targets.py       Validation samples shared by every window length, so their scores compare
│   └── sine.py                 Predicts the sine-movement trials (--sine)
├── protocol/                   Pre-registered study definitions
│   ├── protocol.py             Loads study_v2.json
│   ├── study_v2.json           The study: hyperparameter search, selection and final runs
│   ├── window_sweep.json       Window-length sweep with one fixed, tuned network
│   ├── replication.json        The kept models on KDN and KLL
│   ├── replication_sine.json   The same models on KDN's and KLL's sine-movement trials
│   ├── deviations.json         Every change made after pre-registration
│   ├── fine_round_2.json       Closed, not run
│   └── followup_carry_chunks.json   Closed, not run
├── tuning/                     The study's hyperparameter search
│   ├── space.py                Search space: cells, random draws, anchor configuration
│   ├── make_specs.py           Writes the search-round specs (TS2_*, not stored here)
│   ├── halving.py              Cuts within a cell and the long-window gates
│   ├── budget.py               Compute-time budget check
│   ├── select.py               Picks each cell's winner and the final model; writes choice.json
│   ├── finalize.py             Final runs with fresh seeds
│   ├── window_sweep.py         Specs and run list for the window sweep
│   └── replication.py          Specs and run list for the replication
├── analysis/                   Scoring, statistics and dashboard data
│   ├── score_spec.py           Scores one spec per participant and seed (section 6)
│   ├── stats.py                nMAE scale, per-position scores, per-person effects, decision rule
│   ├── confirm.py              Pre-registered confirmatory analysis
│   ├── build_dashboard.py      Runs every export below, then builds the dashboard (section 7)
│   ├── study_v2_export.py      → src/data/study_v2.json
│   ├── study_v2_waves.py       → src/data/study-v2-waves.json
│   ├── window_sweep.py         → src/data/window_sweep.json
│   ├── replication.py          → src/data/replication.json, replication-waves.json
│   ├── raw_waves.py            → src/data/raw-waves.json
│   ├── sine.py                 → src/data/sine.json, sine-waves.json
│   └── common.py               Helpers shared by the exports
├── dashboard_react/            Results dashboard (React, Mantine, ECharts, built with Vite)
│   └── src/
│       ├── App.tsx             Registers the tabs
│       ├── tabs/               One component per tab
│       ├── charts/             Chart definitions
│       ├── components/         Shared interface components
│       ├── lib/                Data handling, scoring and formatting
│       ├── content/            Help text
│       └── data/               Data files written by analysis/ (in git)
├── results_manifest.py         Checks a copy of the stored study results
├── results_manifest.json       File list and SHA-256 of the stored study results
├── runs/                       (local) Output of every run
├── logs/                       (local) run_queue console output
├── results_v2/                 (local) Stored study results: tuning, final runs, window sweep
├── results_rep/                (local) Stored replication results (KDN, KLL)
└── results_sine/               (local) Stored sine-trial results
```
