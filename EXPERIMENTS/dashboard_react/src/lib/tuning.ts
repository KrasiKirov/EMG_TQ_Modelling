// The hyperparameter tuning tab: every tuning run (session-1 validation), the filters that pick one, and the two final
// models' settings. Everything comes from study_v2.json through lib/v2.ts.
import { choiceOf, chosenConfig, CONFIRM, settingOf, tuningRuns, type TuningRun } from './results';


/** every completed tuning run (overlap cells are not exported) */
export const RUNS: TuningRun[] = tuningRuns();

/** the tuning run a model's values come from */
export const sourceRun = (id: string): TuningRun | undefined => RUNS.find((r) => r.id === chosenConfig(id));

/** best (lowest) validation score per value of a hyperparameter over every tuning run, and the number of runs */
export function bestPerValue(key: 'units' | 'layers' | 'batch'): { value: number; best: number; n: number }[] {
  const by = new Map<number, number[]>();
  for (const r of RUNS) {
    const v = r[key];
    if (v === null || v === undefined) continue;
    by.set(v, [...(by.get(v) ?? []), r.score]);
  }
  return [...by.entries()].sort((a, b) => a[0] - b[0]).map(([value, s]) => ({ value, best: Math.min(...s), n: s.length }));
}

/** the 10 best tuning runs over all cells, best first */
export const topRuns = (n = 10): TuningRun[] => [...RUNS].sort((a, b) => a.score - b.score).slice(0, n);

const CELL_TITLE: Record<string, string> = { w100_full: '1 s window', carry_5s: 'carried state, 5 s chunks', carry_10s: 'carried state, 10 s chunks' };
/** the cell winners ranked by validation score on the targets every cell predicts (how A0 was chosen); overlap cells left out */
export const cellWinners = () =>
  (choiceOf('FE_A0').cellWinners ?? []).filter((w) => !/_o\d+$/.test(w.cell)).map((w) => ({ ...w, title: CELL_TITLE[w.title] ?? w.title }));

/** the n best runs: how many have each units × layers, and the range of dropout and learning rate */
export function topSummary(n = 10) {
  const t = topRuns(n);
  const count = (f: (r: TuningRun) => boolean) => t.filter(f).length;
  const range = (k: 'dropout' | 'lr') => [Math.min(...t.map((r) => r[k] as number)), Math.max(...t.map((r) => r[k] as number))];
  return { n: t.length, u64: count((r) => r.units === 64), l1: count((r) => r.layers === 1), dropout: range('dropout'), lr: range('lr') };
}


export { settingOf };

// ── the page's filters: they pick one tuning run, the way the results page's filters pick one setting ──
export { CELL_NAME } from './labels';
import { CELL_NAME } from './labels';
const CELL_ORDER = Object.keys(CELL_NAME);
export const FILTERS = [
  { key: 'cell', label: 'History' }, { key: 'units', label: 'Units' }, { key: 'layers', label: 'Layers' },
  { key: 'dropout', label: 'Dropout' }, { key: 'lr', label: 'Learning rate' }, { key: 'batch', label: 'Batch' },
] as const;
export type FilterKey = (typeof FILTERS)[number]['key'];

/** a run's value of one filter, as shown */
export function valueOf(r: TuningRun, key: FilterKey): string {
  if (key === 'cell') return CELL_NAME[r.cell] ?? r.cell;
  if (key === 'dropout') return r.dropout.toFixed(3);
  if (key === 'lr') return String(+r.lr.toPrecision(3));
  if (key === 'batch') return r.batch === null ? 'none (chunks)' : String(r.batch);
  return String(r[key]);
}
const order = (r: TuningRun, key: FilterKey): number =>
  key === 'cell' ? CELL_ORDER.indexOf(r.cell) : key === 'batch' ? (r.batch ?? 0) : (r[key] as number);

export const runById = (id: string): TuningRun | undefined => RUNS.find((r) => r.id === id);
/** the page opens on the configuration A0 uses */
export const DEFAULT_RUN = sourceRun('FE_A0')!.id;

const matching = (fixed: Partial<Record<FilterKey, string>>) =>
  RUNS.filter((r) => Object.entries(fixed).every(([k, v]) => valueOf(r, k as FilterKey) === v));
function above(current: TuningRun, key: FilterKey): Partial<Record<FilterKey, string>> {
  const out: Partial<Record<FilterKey, string>> = {};
  for (const f of FILTERS) { if (f.key === key) break; out[f.key] = valueOf(current, f.key); }
  return out;
}
/** a filter's values in order; disabled when no run has it together with the filters above */
export function runOptions(current: TuningRun, key: FilterKey): { value: string; label: string; disabled: boolean }[] {
  const seen = new Map<string, number>();
  for (const r of RUNS) seen.set(valueOf(r, key), order(r, key));
  const fixed = above(current, key);
  return [...seen.entries()].sort((a, b) => a[1] - b[1])
    .map(([v]) => ({ value: v, label: v, disabled: !matching({ ...fixed, [key]: v }).length }));
}
/** the run after choosing key = value: filters above stay, each one below keeps its value if possible, else the best-scoring run's */
export function pickRun(current: TuningRun, key: FilterKey, value: string): TuningRun {
  const fixed: Partial<Record<FilterKey, string>> = { ...above(current, key), [key]: value };
  if (!matching(fixed).length) return current;
  const below = FILTERS.slice(FILTERS.findIndex((f) => f.key === key) + 1);
  for (const f of below) {
    const mine = valueOf(current, f.key);
    if (matching({ ...fixed, [f.key]: mine }).length) { fixed[f.key] = mine; continue; }
    const best = [...matching(fixed)].sort((a, b) => a.score - b.score)[0];
    fixed[f.key] = valueOf(best, f.key);
  }
  return matching(fixed)[0];
}

/** a run's rank among all runs and within its cell (1 = lowest validation nMAE) */
export function rankOf(r: TuningRun): { all: number; of: number; inCell: number; ofCell: number } {
  const all = [...RUNS].sort((a, b) => a.score - b.score);
  const cell = all.filter((x) => x.cell === r.cell);
  return { all: all.indexOf(r) + 1, of: all.length, inCell: cell.indexOf(r) + 1, ofCell: cell.length };
}
export const cellRuns = (cell: string) => RUNS.filter((r) => r.cell === cell);
/** cell winners (study v2's choice) by tuning-config id */
export const isCellWinner = (r: TuningRun) => Object.values(CONFIRM.choice.cell_winners).includes(r.id);
