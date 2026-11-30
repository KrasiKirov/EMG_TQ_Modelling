"""The study v2 protocol (pre-registration): EXPERIMENTS/protocol/study_v2.json, loaded as a plain dict.

The committed JSON is the pre-registration; its commit time is the evidence. ``load`` adds ``hash`` (SHA-256 of the
file bytes) and ``deviations`` (EXPERIMENTS/protocol/deviations.json, kept by hand, outside the hash).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

from EXPERIMENTS.paths import PROTOCOL_DIR, RESULTS_REP, RESULTS_V2, ROOT

PATH = PROTOCOL_DIR / 'study_v2.json'


@dataclass(frozen=True)
class Study:
    """A pre-registered study: its protocol file, the spec ids that belong to it, and where its runs are saved.
    Study runs record the protocol file's hash."""
    name: str
    protocol_file: Path
    prefixes: tuple
    results: Path


STUDIES = {
    'study_v2': Study('study_v2', PATH, ('TS2_', 'FE_'), RESULTS_V2),
    'replication': Study('replication', PROTOCOL_DIR / 'replication.json', ('RP_',), RESULTS_REP),
}


def retired_cell(entry: dict) -> bool:
    """True for a protocol cell with a window overlap other than full (o75, o50, o0): retired 2026-11-24, when the
    team kept full overlap only. Their finished runs are still reported (F2); they are never tuned or run again."""
    return entry.get('overlap', 'full') != 'full'


def live_cells(protocol: dict) -> dict[str, dict]:
    """The protocol's cells without the retired overlap cells (the protocol file itself is never edited)."""
    return {c: v for c, v in protocol['cells'].items() if not retired_cell(v)}


def study_of(exp_id: str) -> Study | None:
    """The study a spec id belongs to (by its prefix), or None for a v1 experiment."""
    for st in STUDIES.values():
        if exp_id.startswith(st.prefixes):
            return st
    return None


def load(path: Path | str = PATH) -> dict:
    path = Path(path)
    raw = path.read_bytes()
    out = json.loads(raw)
    out['hash'] = hashlib.sha256(raw).hexdigest()
    dev = path.parent / 'deviations.json'
    out['deviations'] = json.loads(dev.read_text()) if dev.exists() else []
    return out


_MISSING = object()


def file_at(rel_path: str, commit: str) -> bytes:
    """The bytes of a repository file as committed at ``commit``."""
    return subprocess.run(['git', 'show', f'{commit}:{rel_path}'], cwd=ROOT, capture_output=True, check=True).stdout


def registered_unchanged(rel_path: str, commit: str, ignore=('deviations',)) -> None:
    """Refuse (ValueError) when a protocol file's registered fields differ from the file at its registration
    ``commit``: every top-level key outside ``ignore`` must have the same value (a missing key counts as changed)."""
    then, now = json.loads(file_at(rel_path, commit)), json.loads((ROOT / rel_path).read_text())
    changed = sorted(k for k in set(then) | set(now) if k not in ignore and then.get(k, _MISSING) != now.get(k, _MISSING))
    if changed:
        raise ValueError(f'{rel_path}: registered field(s) {changed} changed since {commit}')

