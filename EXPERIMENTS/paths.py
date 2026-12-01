"""Folders of the repository, in one place (pathlib.Path)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / 'EXPERIMENTS'
CONFIGS = EXP / 'configs'                 # one spec per experiment
RUNS = EXP / 'runs'                       # where run and run_queue write every run (not in git)
# The registered studies' results (not in git). Only the dashboard export reads them; no run writes here.
RESULTS_V2 = EXP / 'results_v2'           # the study: tuning, final runs, window sweep (protocol.STUDIES)
RESULTS_REP = EXP / 'results_rep'         # replication on KDN and KLL (protocol.STUDIES)
RESULTS_SINE = EXP / 'results_sine'       # their sine-movement trials (protocol/replication_sine.json)
PROTOCOL_DIR = EXP / 'protocol'           # pre-registrations
LOGS = EXP / 'logs'                       # run_queue console output (not tracked)
DASH_DATA = EXP / 'dashboard_react' / 'src' / 'data'
