"""
The study result files (not in git) and their SHA-256, so a copy can be checked complete and unchanged.

    python -m EXPERIMENTS.results_manifest check                    # this checkout's EXPERIMENTS/results_* folders
    python -m EXPERIMENTS.results_manifest check --base D:/copy     # a folder holding results_v2, results_rep, ...
    python -m EXPERIMENTS.results_manifest write                    # after new study runs: rewrite the manifest

The manifest is EXPERIMENTS/results_manifest.json: {folder: {path inside the folder, with /: sha256}}. Log files and
.DS_Store are not part of it. check exits with 1 and lists each missing, extra or changed file.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from EXPERIMENTS.paths import EXP
from EXPERIMENTS.pipeline.provenance import sha256_file

FOLDERS = ('results_v2', 'results_rep', 'results_sine')
MANIFEST = EXP / 'results_manifest.json'


def _files(folder: Path) -> list[str]:
    """POSIX paths of the result files under ``folder``, sorted; logs and .DS_Store are skipped."""
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob('*')
                  if p.is_file() and p.name != '.DS_Store' and p.suffix != '.log')


def build(base: Path) -> dict[str, dict[str, str]]:
    """{folder: {relative path: sha256}} of FOLDERS under ``base`` (absent folders are left out)."""
    out = {}
    for name in FOLDERS:
        folder = Path(base) / name
        if folder.is_dir():
            out[name] = {rel: sha256_file(str(folder / rel)) for rel in _files(folder)}
    return out


def check(manifest: dict, base: Path) -> list[str]:
    """One line per missing, extra or changed file under ``base``; empty when the copy is complete."""
    lines = []
    for name, files in manifest.items():
        folder = Path(base) / name
        if not folder.is_dir():
            lines.append(f'missing folder {name} ({len(files)} files)')
            continue
        have = set(_files(folder))
        lines += [f'missing {name}/{rel}' for rel in sorted(set(files) - have)]
        lines += [f'extra {name}/{rel}' for rel in sorted(have - set(files))]
        lines += [f'changed {name}/{rel}' for rel in sorted(set(files) & have)
                  if sha256_file(str(folder / rel)) != files[rel]]
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('action', choices=['write', 'check'])
    ap.add_argument('--base', default=str(EXP), help='folder holding the results folders (default: EXPERIMENTS/)')
    a = ap.parse_args(argv)
    if a.action == 'write':
        m = build(Path(a.base))
        MANIFEST.write_text(json.dumps(m, indent=1, sort_keys=True) + '\n')
        kinds = Counter(Path(rel).suffix for files in m.values() for rel in files)
        print(f'wrote {MANIFEST}: {sum(kinds.values())} files in {len(m)} folders ('
              + ', '.join(f'{n} {k}' for k, n in sorted(kinds.items())) + ')')
        return 0
    m = json.loads(MANIFEST.read_text())
    lines = check(m, Path(a.base))
    print('\n'.join(lines + [f'{len(lines)} problems in {a.base}' if lines else
                             f'complete: {sum(map(len, m.values()))} files in {a.base}']))
    return 1 if lines else 0


if __name__ == '__main__':
    raise SystemExit(main())
