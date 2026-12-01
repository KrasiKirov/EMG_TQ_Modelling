# EMG to ankle torque

Code for modelling the relation between EMG and ankle torque with system identification and machine learning.
This README covers the machine-learning code (Python): an LSTM that predicts ankle torque from four EMG channels
(GM, GL, SOL, TA) and the ankle angle. Each model is trained on a person's session 1 and tested on their session 2.

1. [Overview](#1-overview)
2. [Repository layout](#2-repository-layout)
3. [From recording to prediction](#3-from-recording-to-prediction)
4. [Setup](#4-setup)
5. [Recordings](#5-recordings)
6. [Running the code](#6-running-the-code)
7. [Results](#7-results)
8. [Running a new experiment](#8-running-a-new-experiment)
9. [Dashboard](#9-dashboard)
10. [Other folders and history](#10-other-folders-and-history)

---

## 1. Overview

The Python code is split into two packages:

- **`ML/`** turns a recording into training data and trains the LSTM. It never reads experiment files or writes
  results.
- **`EXPERIMENTS/`** runs experiments: it reads an experiment spec, calls `ML/`, saves and scores the results, and
  builds the dashboard.

One run trains one model for one spec, one person and one seed. It starts at `main()` in
`EXPERIMENTS/pipeline/run.py`:

1. **Settings.** `settings.load_config` reads `EXPERIMENTS/configs/<spec>.json` and fills in the settings the spec
   leaves out from the defaults (`BASE` in `settings.py`). Unknown settings are refused, and so are values outside
   the allowed lists of `passive`, `model` and `state`; numbers (window, units, dropout, ...) are not checked.
2. **Provenance.** The run records the git commit, whether the code had uncommitted changes (`git_dirty`), the
   SHA-256 of the recording and the Python, NumPy and TensorFlow versions.
3. **Data.** `ML.dataset.prepare.prepare` builds the train, validation and test arrays (signal path below).
4. **Training.** `fitters.fit` picks the trainer from the `state` setting: `reset` uses `ML/training/windowed.py`
   (state reset at every window), `carry` uses `ML/training/carried.py` (state carried through each trial).
5. **Output.** The session-2 predictions, the validation predictions and a JSON summary are saved.

Signal path inside `ML/` (settings of spec `FE_A0`; every run rebuilds the data from the recording, no cache):

```text
.flb recording, 1 kHz: position, torque, 4 EMG          preprocessing/flb_reader.py
  -> sort trials: MVC / passive / active, session 1 / 2  preprocessing/trials.py
  -> EMG envelope: band-pass 30-300 Hz, rectify,         preprocessing/emg_envelope.py
     2 Hz low-pass, forward-only (as in real time)
  -> 100 Hz, first and last 1 s of each trial dropped    dataset/bundle.py
  -> scale each EMG channel by its session-1             dataset/emg_norm.py
     training maximum
  -> target = measured torque - passive torque           preprocessing/passive_map.py
  -> session 1: first 80 % of each trial trains,         dataset/splits.py
     the rest validates (after a one-window gap,
     without the trial's last window); session 2: test
  -> LSTM (64 units, 1 layer, state carried through      training/carried.py
     each trial, trained in 2 s chunks)
  -> torque (Nm) for every session-2 sample from the     saved by EXPERIMENTS/pipeline/outputs.py
     window's last step on (all but the first 19)
```

[Section 3](#3-from-recording-to-prediction) gives each step in detail.

## 2. Repository layout

**`ML/`: recording to prediction**

| File | Purpose |
|---|---|
| `config.py` | People and their `.flb` files (`SUBJECTS`), data folder, sampling rates, trims, 80 % train split, training schedule (`TRAINING`), per-person trial and passive-torque overrides |
| `preprocessing/flb_reader.py` | `read_flb`: reads a REKLAB `.flb` file into one `Trial` per trial |
| `preprocessing/trials.py` | Sorts trials into MVC, passive and active from their comments; splits passive trials into holds |
| `preprocessing/emg_envelope.py` | EMG envelope (band-pass, rectify, low-pass, forward-only) |
| `preprocessing/passive_map.py` | Angle-to-passive-torque map from relaxed holds; passive torque at any angle |
| `dataset/bundle.py` | `load_subject`: one person as 100 Hz trial records plus each session's passive map |
| `dataset/check_subject.py` | Prints how a recording is read (channels, trial types, sessions, passive torque, flat EMG) |
| `dataset/emg_norm.py` | Scales each EMG channel by its maximum in the session-1 training part |
| `dataset/splits.py` | Train/validation split, session-2 test set, sliding windows, whole-trial streams |
| `dataset/prepare.py` | `prepare`: runs all of the above |
| `models/lstm.py` | `build_lstm`: stacked LSTM layers with dropout and one linear output (Nm) |
| `training/windowed.py` | `fit_predict`: training with the state reset at every window (`state: reset`) |
| `training/carried.py` | `fit_predict_carry`: training on whole trials, state carried between chunks (`state: carry`) |
| `training/weights.py` | SHA-256 of a model's starting weights, to check that two runs started identically |

`training/carried.py` builds its own network (`build_seq`), because carrying the state needs the states as inputs and
outputs; it is kept apart from `models/lstm.py` on purpose.

**`EXPERIMENTS/`: run, score, show**

| File or folder | Purpose |
|---|---|
| `pipeline/run.py` | Entry point: one spec, one person, one seed |
| `pipeline/run_queue.py` | Many runs in parallel, one process each; logs to `EXPERIMENTS/logs/` |
| `pipeline/settings.py`, `spec.py` | Default settings, allowed values, retired settings; reading and checking a spec |
| `pipeline/fitters.py`, `outputs.py`, `provenance.py` | Choosing the trainer; writing the result files; git and data hashes |
| `pipeline/common_targets.py`, `sine.py` | Helpers for the study runs (shared validation targets, sine-movement trials) |
| `configs/` | One JSON spec per experiment; `TEMPLATE_reference.json` is the template |
| `protocol/` | Pre-registered studies (`study_v2.json`, `window_sweep.json`, `replication.json`, `replication_sine.json`) and `deviations.json` |
| `tuning/` | Study v2 hyperparameter search: spec generation, selection, final specs |
| `analysis/score_spec.py` | Scores every person and seed of a spec; compares two copies of a run |
| `analysis/` (the rest) | The studies' analyses and the dashboard's data export; `build_dashboard.py` rebuilds everything |
| `dashboard_react/` | Results dashboard (React, Mantine, ECharts), built into one self-contained HTML file |
| `paths.py` | All folder paths |
| `results_manifest.py`, `.json` | The study result files (not in git) with their SHA-256; checks a copy |

`scripts/run_study_v2.sh` runs all of study v2 (tuning rounds, then the final runs). The tuning rounds' specs
(`TS2_...`) are written by `tuning/make_specs.py` when a round runs; nothing that scores or shows results reads them.

## 3. From recording to prediction

One participant, settings of the study v2 model A0 (spec `EXPERIMENTS/configs/FE_A0.json`):

1. **Read** the `.flb` file (`read_flb`): 1 kHz, one `Trial` per trial.
2. **Sort the trials** (`classify_trials`, `ML.config.TRIAL_OVERRIDES`): active trials of session 1 (lab "test")
   and session 2 ("retest"), and passive trials.
3. **Envelopes** of the 4 EMG channels: band-pass 30–300 Hz (4th order), rectify, 2 Hz low-pass (2nd order), all
   forward-only.
4. **100 Hz:** inputs are every 10th sample; the torque is down-sampled with a zero-phase FIR filter before the end
   is cut, so no kept target sits at a filter edge. The first 1 s and last 1 s of each trial are dropped. Each active
   trial becomes a record with `env_raw` (T, 4), `pos` (T,) rad, `tq` (T,) Nm, `t` (T,) s, its session and mean
   angle.
5. **Target** = measured torque − passive torque (setting `passive: static`). The passive torque is looked up at each
   sample's angle in the map of that trial's own session, built from its static relaxed holds. IES, KDN and KLL have
   no usable holds: their maps come from `ML.config.METADATA_PASSIVE`. YES's maps use the worksheet values in
   `ML.config.PASSIVE_TORQUE_OVERRIDES`. `passive: none` keeps the total torque.
6. **EMG scaling:** each channel ÷ its largest value in the training part of the session-1 trials.
7. **Split** (session 1 → session 2, results folder `S1toS2`): in every session-1 trial the first 80 % of windows
   train; validation starts one window length later, so no validation window reuses a training sample, and stops
   before the trial's last window (`splits.build`; `splits.streams` uses the same samples for the carried model).
   Every session-2 trial is test data. To compare window lengths on the same samples, each run also marks the
   validation targets that every window length up to 10 s has (`EXPERIMENTS/pipeline/common_targets.py`, saved as
   `common` in the validation file). Study runs (`TS2_`, `FE_`, `RP_`) also require every training trial to keep at
   least 5 s of them.
8. **Inputs:** each sample is [GM, GL, SOL, TA, angle]. A0 (`state: carry`) reads whole trials; its window of 20
   only sets the first 19 samples of each trial that are not scored, so it is scored on the same samples as a 0.2 s
   windowed model. With `state: reset` the input is a window of 20 consecutive samples (0.2 s) × 5 = (20, 5), the
   target is the torque at its last sample, and a new window starts at every sample.
9. **Model:** A0 is a 64-unit, 1-layer LSTM with dropout 0.017, trained on whole trials in chunks of 200 samples
   with its state carried between chunks (`training/carried.py`). Nadam starting at learning rate 0.00754, with
   gradient clipping (norm 1), MSE loss, learning rate × 0.5 after 6 epochs without improvement (never below 1e-6),
   early stopping after 15, at most 400 epochs (`ML.config.TRAINING`), samples in time order (no shuffling).
   The model keeps the weights of the epoch with the lowest validation loss. An epoch whose validation loss is NaN
   never counts as the best; if no epoch has a finite validation loss, the run stops with `FloatingPointError`.
10. **Output:** torque predictions (Nm) for every sample of session 2 that a window ends on, plus the validation
    predictions.

A spec can change only the passive target, window length, state, chunk, network size, dropout, learning rate and
batch ([section 8](#8-running-a-new-experiment)). The fixed processing lives in:

| What | Where |
|---|---|
| Sampling rates, trims, 80 % split, training schedule, per-person overrides | `ML/config.py` |
| Filter cut-offs and orders | `ML/preprocessing/emg_envelope.py` |
| Active-trial rule (torque SD above 30 Nm dropped), device-step detection | `ML/preprocessing/trials.py` |
| What counts as a static relaxed hold | `ML/preprocessing/passive_map.py` |
| Validation gap and last-window rule | `ML/dataset/splits.py` |

Training details kept as they are so the registered runs reproduce:

- **Plateau rule:** the carried-state model counts any improvement (more than 1e-12) for early stopping and the
  learning-rate cut; Keras's `ReduceLROnPlateau` in the windowed model needs more than 1e-4.
- **Carried-state loss:** the mean over each chunk's target samples, so samples in a chunk with few targets (a
  trial's first chunk, the chunk holding the training cut) weigh more than samples in a full chunk.
- **Target scale:** the target is in Nm and is not scaled, so the loss size and the effective learning rate differ
  per person.

Other things to know:

- **No cache:** every run builds the person's data from the recording (about 0.2 s).
- **Memory:** every window is copied into memory (`N × window × 5` float32), so a 10 s window run needs several GB;
  run the 5 s and 10 s windows with fewer parallel jobs (`run_queue --workers`).
- **Seeds:** `--seed N` calls `tf.keras.utils.set_random_seed(N)` before the model is built, which fixes the
  starting weights and the dropout masks (windows are fed in time order, never shuffled). Each run's JSON records
  the seed and `train_info.init_weights_sha256`, a SHA-256 of the starting weights, so two runs with the same seed can
  be checked to have started from the same weights. The final studies use seeds 10–19 (main study) and 10–14 (window
  sweep, replication). With one thread on the CPU and the same library versions (also in the JSON), a run repeats
  exactly.

## 4. Setup

Requirements: Python 3.13 (the lock file was made with it), Node.js 20 (only to build the dashboard), Git.
No GPU is needed; everything trains on the CPU.

```sh
git clone https://github.com/reklab/EMG_TQ_Modelling.git
cd EMG_TQ_Modelling
```

Create an environment and install the pinned packages.

macOS / Linux:

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-lock.txt
```

Windows (PowerShell):

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-lock.txt
```

The code itself needs only `numpy`, `scipy` and `tensorflow` (with `keras` and `h5py`, installed by TensorFlow).
Check the install:

```sh
python -c "import tensorflow as tf, numpy, scipy; print(tf.__version__)"
```

## 5. Recordings

The recordings are not in git: they are participant data. Ask the REKLAB supervisor for access to the lab's shared
storage. The November 2026 recordings are under `Capstone/isometric/<ID>_<date>/`.

| Person | File | Note |
|---|---|---|
| IES | `IES_081024.flb` | registered with the `IES01` channel order (`ML/config.py`) |
| YES | `YES_281124.flb` | |
| EG | `EG_121224.flb` | |
| CH | `CH_151224.flb` | |
| JM | `JM_140325.flb` | |
| HM | `HM_110425.flb` | registered with the `IES01` channel order (`ML/config.py`) |
| KDN | `KDN_091126.flb` | replication (November 2026) |
| KLL | `KLL_131126.flb` | replication (November 2026) |

Put the files in `data/subjects/` at the repository root, or keep them elsewhere and set `EMG_DATA_DIR`:

```sh
export EMG_DATA_DIR=/path/to/recordings          # macOS / Linux
$env:EMG_DATA_DIR = "D:\lab\recordings"          # Windows PowerShell
```

Check how a recording is read (channels, each trial's type and session, passive torque, EMG):

```sh
python -m ML.dataset.check_subject JM
```

It ends with `load_subject: OK, 16 active trials` and exit code 0. IES prints one `WARNING` and exits with 1: its
session-1 comments name no session, so its unlabelled trials go to session 1, which is correct for that file.

### Adding a new person

1. Put the `.flb` file in `data/subjects/` and see what its trial comments alone give:

   ```sh
   python -m ML.dataset.check_subject --file data/subjects/ID_ddmmyy.flb
   ```

   It prints the channel names in the file header above the names it uses (`Channels`) and the EMG channels it
   found (`EMG channels`).
2. **Channel order.** Every recording so far names its channels in the header, in the order `Position, Torque, TA
   EMG, MG EMG, Sol EMG, LG EMG`, and is read by those names. Register the person in `SUBJECTS` in `ML/config.py` as
   `'ID': ('ID_ddmmyy.flb', 'default')`. `'IES01'` ignores the header and maps the six channels by position, assuming
   that same lab layout (IES and HM use it; for them it gives the same result as their header names). A header with
   no names gives a `NOTE`: with `'default'` the reader then assumes `position, torque, GM, GL, SOL, TA`, which is
   *not* the lab layout above, so for such a file check the order against the recording sheet and use `'IES01'` if it
   follows the lab layout.
3. **Channel names.** The names in the file header are lower-cased and renamed (`pos` → `position`, `tq` →
   `torque`, `mg_emg` → `gm`, `lg_emg` → `gl`, `sol_emg` → `sol`, `ta_emg` → `ta`); for other header names, add them
   to `_CANONICAL_NAMES` in `ML/preprocessing/flb_reader.py`. Check that `EMG channels` lists all four of `gm, gl,
   sol, ta`: an EMG-like name outside them (one containing `emg`, `mg`, `lg`, `gm`, `gl`, `sol` or `ta`) stops the run
   with `unexpected EMG column(s)`, but a name with none of those letters is skipped without an error. A recording in
   which an EMG channel is flat in every trial is refused.
4. **Trial types and sessions** come from each trial's comment: starting with `mvc` = MVC; containing `passive` =
   passive; anything else = active. `retest` = session 2; `test` or `repeat` = session 1. Active trials with a
   torque standard deviation above 30 Nm are dropped. If the comments do not name the sessions reliably, list each
   session's 1-based trial numbers in `TRIAL_OVERRIDES` (examples: YES, KDN, KLL).
5. **Passive torque** comes from the relaxed static holds in the passive trials. A person without holds needs the
   per-angle values from the experiment sheet in `METADATA_PASSIVE` (examples: IES, KDN, KLL);
   `PASSIVE_TORQUE_OVERRIDES` holds per-session worksheet values (example: YES).
6. Run `python -m ML.dataset.check_subject ID` until it reports no `WARNING` and ends with `load_subject: OK`, then
   make one test run with `--out-root` (see [One run](#one-run)).

## 6. Running the code

Run every command from the repository root (the folder containing `ML/` and `EXPERIMENTS/`); the code is imported as
packages, so `python -m` does not find it from inside a subfolder.

### One run

```sh
python -m EXPERIMENTS.pipeline.run --exp FE_A0 --subject JM --seed 10 --out-root runs_test
```

| Option | Meaning |
|---|---|
| `--exp` | Spec in `EXPERIMENTS/configs/`, without `.json` |
| `--subject` | Person's initials (table above) |
| `--seed` | Sets the starting weights and dropout masks; the same seed repeats the run |
| `--out-root DIR` | Write to `DIR/<spec>/<person>/S1toS2/` instead of the results folder |
| `--threads N` | CPU threads (default 1; more is faster but not bit-for-bit repeatable) |
| `--save-weights` | Also save the trained (best-epoch) weights (`seed<k>.weights.h5`) |
| `--sine` | Also predict the person's sine-movement trials (KDN, KLL); writes to `EXPERIMENTS/results_sine/` unless `--out-root` is given |

Use `--out-root` for tests with study specs (`FE_`, `TS2_`, `RP_`): without it the run is written into the study's
results folder and counted by its analyses. The run prints one line when it finishes: epochs, best epoch and
training time.

The study kept two models: `FE_A0`, the carried 2 s model (state carried through each trial, trained in 2 s chunks),
and `FE_cell_w50_full`, the 0.5 s reset window (state reset at every 0.5 s window). `RP_A0` and `RP_w50` are the same
settings for the two new people.

### Many runs

`run_queue` runs every spec × person × seed combination in parallel, one CPU thread per job (default 13 jobs at a
time). Each job's output goes to `EXPERIMENTS/logs/`.

```sh
python -m EXPERIMENTS.pipeline.run_queue --exps TEMPLATE_reference --subjects IES YES EG CH JM HM --seeds 10 11 12 13 14 --workers 6
```

- Every job is trained, overwriting any saved result; a restarted queue starts again from the first job.
- `run_queue` has no `--out-root`: jobs of `FE_`, `TS2_` or `RP_` specs overwrite the registered studies' results.
- `--skip-file` leaves out jobs another queue is running; `--jobs-file` adds jobs in a given order (both JSON lists
  of `[spec, person, "S1toS2", seed]`).
- 5 s and 10 s windows need several GB of memory per job; use fewer `--workers`.

`scripts/run_study_v2.sh` runs all of study v2 (macOS only, it uses `caffeinate`; see the comments at its top). Its
results already exist, and running it trains every step again and overwrites them.

## 7. Results

The spec id decides the results folder:

| Spec id | Results folder |
|---|---|
| `TS2_...`, `FE_...` (study v2, window sweep) | `EXPERIMENTS/results_v2/` |
| `RP_...` (replication on new people) | `EXPERIMENTS/results_rep/` |
| any spec run with `--sine` | `EXPERIMENTS/results_sine/` |
| anything else | `EXPERIMENTS/results/` |

Each run writes `<spec>/<person>/S1toS2/` in that folder. None of the results folders are in git (see
[Getting the study results](#getting-the-study-results)).

| File | Contents |
|---|---|
| `seed<k>.npz` | Session-2 predictions: `y_pred` (Nm), `y_own_target` (measured target, Nm), `trial`, `angle` (rad), `t` (s), `session` |
| `seed<k>_val.npz` | Session-1 validation predictions: `y` (target, Nm), `y_pred`, `trial`, `last` (sample index), `angle`, `t`, `session`, `common` (the targets every window length shares) |
| `seed<k>.json` | All settings, epochs, best epoch, timing, provenance |
| `seed<k>_sine.npz` | With `--sine`: per sine-trial sample its session, time, position, measured and passive torque, target and prediction |
| `seed<k>.weights.h5` | With `--save-weights`: the trained (best-epoch) weights |

Runs made on uncommitted code are kept and scored, with `git_dirty: true` in their JSON. Commit before study runs
so the record shows which code made them.

### Getting the study results

The registered studies' results (`results_v2` 1.4 GB, `results_rep` 26 MB, `results_sine` 22 MB) are on the lab's
shared storage, next to the recordings, in `Capstone/results/`. Copy the three folders into `EXPERIMENTS/`, then
check the copy against the list of files and SHA-256 hashes kept in git (`EXPERIMENTS/results_manifest.json`):

```sh
python -m EXPERIMENTS.results_manifest check
```

It prints `complete: 6074 files in <folder>` (exit code 0), or each `missing`, `extra` or `changed` file (exit code
1). To check a copy elsewhere without moving it, add `--base <folder holding results_v2, results_rep and
results_sine>`. With the results in place, `build_dashboard` rebuilds the dashboard's data, and `score_spec FE_A0`
and `--compare-root EXPERIMENTS/results_v2` (section 8) work. After adding or re-running study runs, rewrite the list
with `python -m EXPERIMENTS.results_manifest write`, commit it, and copy the folders to the shared storage again.

## 8. Running a new experiment

**1. Write a spec.** Copy the template; the file name must match `"id"`, and the id must not start with `TS2_`,
`FE_` or `RP_` (those write into the registered studies' folders).

```sh
cp EXPERIMENTS/configs/TEMPLATE_reference.json EXPERIMENTS/configs/MY_two_layers.json
```

Only `"changes"` affects training; settings left out keep their defaults from `BASE` in
`EXPERIMENTS/pipeline/settings.py`.

```json
{
  "id": "MY_two_layers",
  "title": "Carried 2 s model with 2 LSTM layers",
  "description": "Does a second layer help on session 2?",
  "tags": ["my experiments"],
  "changes": {
    "model": "lstm",
    "passive": "static",
    "state": "carry",
    "chunk": 200,
    "window": 20,
    "units": 64,
    "layers": 2,
    "dropout": 0.017,
    "lr": 0.00754
  }
}
```

| Setting | Values | Meaning |
|---|---|---|
| `model` | `"lstm"` | The only model |
| `passive` | `"static"`, `"none"` | `static`: active torque (measured minus passive) is the target; `none`: total torque |
| `window` | integer, 10 ms steps | Input window: `20` = 0.2 s. With `carry` the model reads whole trials and the first `window - 1` samples of each trial are not scored |
| `state` | `"reset"`, `"carry"` | LSTM state reset at every window, or carried through the whole trial |
| `chunk` | integer or `null` | `carry` only: samples per training chunk (`200` = 2 s; `null` = `window`); keep it at least `window` |
| `units` | integer | LSTM units per layer; the team limit is 64 (not checked by the code) |
| `layers` | integer | Number of LSTM layers |
| `dropout` | 0 to 1 | Dropout after each LSTM layer |
| `lr` | number or `null` | Learning rate (`null` = 0.003) |
| `batch` | integer or `null` | `reset` only: windows per batch (`null` = 64) |

Only `passive`, `model` and `state` are checked against these values; the numbers are not checked. Everything else
(filters, trims, EMG scaling, training schedule, session split) is fixed; [section 3](#3-from-recording-to-prediction)
lists where each lives.

**2. Test one run, then run everyone:**

```sh
python -m EXPERIMENTS.pipeline.run --exp MY_two_layers --subject JM --seed 0
python -m EXPERIMENTS.pipeline.run_queue --exps MY_two_layers --subjects IES YES EG CH JM HM KDN KLL --seeds 10 11 12 --workers 6
```

**3. Score the results.** Results are in `EXPERIMENTS/results/MY_two_layers/<person>/S1toS2/`. For each person
this prints the seeds found and R², mean absolute error (Nm) and nMAE (the error divided by the person's torque
scale, the 99th percentile of |target|), summarised as on the dashboard: one score per seed (the mean over the
session-2 positions, one trial per ankle position; for R² the median), then the median over seeds. The `all` row is
the median of the person rows. It scores from 1 s after each trial's start, as the dashboard does.

```sh
python -m EXPERIMENTS.analysis.score_spec MY_two_layers
```

For the study's carried 2 s model (`score_spec FE_A0`, read from its own folder `EXPERIMENTS/results_v2`):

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

`--csv scores.csv` also writes one row per person, seed and position (`spec,person,seed,trial,angle_rad,r2,mae_nm,nmae`)
for plots or statistics. `--from-s 9.99` scores from 9.99 s after each trial's start, as the window sweep on the
dashboard does.

`score_spec` scores one folder. The dashboard's carried 2 s model has seeds 10–19: seeds 10–12 are in
`FE_cell_carry_2s` and 13–19 in `FE_A0`; together they give its 0.042. For a setting that starts predicting late
(5 or 10 s windows) a single position's nMAE can differ from the dashboard's in the 4th decimal: the dashboard divides
every setting by the carried 2 s model's scale, `score_spec` by the run's own.

**Check a new setup.** Re-run one registered run into a test folder and compare it with the stored one:

```sh
python -m EXPERIMENTS.pipeline.run --exp FE_A0 --subject JM --seed 13 --out-root runs_test
python -m EXPERIMENTS.analysis.score_spec FE_A0 --root runs_test --compare-root EXPERIMENTS/results_v2
```

With the package versions in `requirements-lock.txt` it prints `JM seed13: predictions identical` (exit code 0); the
run takes about 10 minutes on a laptop CPU (Apple M3, one thread). The targets line reports that 0.1 % of the samples
differ, from t = 89.01 s: runs made before 23 November 2026 store the torque target from before a fix (the torque is
now down-sampled before the last second of each trial is cut off), and this is expected.

## 9. Dashboard

The dashboard has four tabs: Hyperparameter tuning (session 1), Window length (session 2), New subjects (KDN and
KLL, including their sine-movement trials) and Torque prediction results (measured against predicted torque at every
position, for the two kept models). Its data files are in git (`EXPERIMENTS/dashboard_react/src/data/*.json`) and are
compiled into the page, so it opens without the recordings, the results or the specs.

```sh
cd EXPERIMENTS/dashboard_react
npm ci             # first time only
npm run dev        # live server, usually at http://localhost:5173
npm run build      # or: one self-contained file, dist/index.html, that opens offline
cd ../..
```

**Updating it after study runs.** After re-running or adding runs of the registered studies, rebuild the data files
and the page from the repository root:

```sh
python -m EXPERIMENTS.analysis.build_dashboard            # data files, then npm run build
python -m EXPERIMENTS.analysis.build_dashboard --no-npm   # data files only
```

This needs `EXPERIMENTS/results_v2/` and `EXPERIMENTS/results_rep/` (see [Getting the study
results](#getting-the-study-results)), and `EXPERIMENTS/results_sine/` for the sine section (without it that step is
skipped and the current `sine.json` is kept). It stops at the first step that fails and names it. It runs on macOS
only: its first step reads the computer's description (`system_profiler`, `sysctl`) for the page's "Processing
capabilities" card, so the card describes the Mac that rebuilt the data.

**New experiments do not appear automatically.** Every export script reads only the registered studies' folders and
the spec lists in their protocol files; `EXPERIMENTS/results/` is never read. To show a new experiment:

1. Write an export script in `EXPERIMENTS/analysis/` (`raw_waves.py` is the smallest to copy) that writes
   `EXPERIMENTS/dashboard_react/src/data/<name>.json`, and add it to `STEPS` in `build_dashboard.py`.
2. Add a tab in `src/tabs/` that reads the JSON (`RawTab.tsx` reads its data through `src/lib/rawResults.ts`), and add
   it to the page list and page switch in `src/App.tsx`.
3. Rebuild with `python -m EXPERIMENTS.analysis.build_dashboard`.

The two models on the Torque prediction results tab are set in `MODELS` in `EXPERIMENTS/analysis/raw_waves.py`, with
their names and colours in `src/lib/rawResults.ts` and `RawTab.tsx`.

## 10. Other folders and history

| Folder | Contents |
|---|---|
| `exp_gui/` | MATLAB App Designer GUIs and signal generators used to run the experiments |
| `exp_model/` | Simulink real-time models (Speedgoat) of the ankle device |
| `functions/` | MATLAB helpers (EMG envelope, multi-input models, data reading and plotting) |
| `ES_sandbox/` | MATLAB system-identification model of the EMG-torque relation |
| `.github/workflows/` | CI: dashboard typecheck on every push and pull request; GitHub Pages deploy from `main` (only in `reklab/EMG_TQ_Modelling`; forks only build the page) |

**History.** Options and models no longer used were removed in November 2026:

- 24–26 November: the window-overlap settings, per-angle loss scaling, the input step, and the options and 84 specs
  that only the experiments before study v2 used, with the zero-phase envelope and its descriptive study v2 arm
  `FE_A0_zerophase` (whose saved runs stay).
- 26 November: the EMG rest detection, which only the retired per-sample rest weight used, when `research/` was split
  into `dataset/` and `training/`.
- 30 November: the lagged-ridge baseline (study v2 arm A1), whose saved runs are still reported. The recordings
  started being read without pandas, and the helpers that only study v2 and the sine follow-up use (common
  validation targets, loading the sine trials) moved to `EXPERIMENTS/pipeline/`.

Run records from before 26 November also store retired settings such as `balance`, `emg` or `input_step`, at the one
value the pipeline now always uses; `RETIRED` in `EXPERIMENTS/pipeline/settings.py` lists them with the date each
was retired.
