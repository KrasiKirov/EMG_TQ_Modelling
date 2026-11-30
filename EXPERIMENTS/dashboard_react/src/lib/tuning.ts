// The hyperparameter tuning tab: the 0.5 s window's tuning runs (session-1 validation), the filters that pick one,
// and its final values. Everything comes from the page data through lib/v2.ts.
import { chosenConfig, CONFIRM, settingOf, tuningRuns, type TuningRun } from './results';

/** the history the tab shows: the 0.5 s window */
export const HISTORY = 'w50_full';

/** every completed tuning run of the 0.5 s window */
export const RUNS: TuningRun[] = tuningRuns().filter((r) => r.cell === HISTORY);

/** the tuning run a model's values come from */
export const sourceRun = (id: string): TuningRun | undefined => tuningRuns().find((r) => r.id === chosenConfig(id));

/** best (lowest) validation score per value of a hyperparameter over the runs, and the number of runs */
export function bestPerValue(key: 'units' | 'layers' | 'batch'): { value: number; best: number; n: number }[] {
  const by = new Map<number, number[]>();
  for (const r of RUNS) {
    const v = r[key];
    if (v === null || v === undefined) continue;
    by.set(v, [...(by.get(v) ?? []), r.score]);
  }
  return [...by.entries()].sort((a, b) => a[0] - b[0]).map(([value, s]) => ({ value, best: Math.min(...s), n: s.length }));
}

/** the runs, best (lowest validation score) first */
export const ranked = (): TuningRun[] => [...RUNS].sort((a, b) => a.score - b.score);

export { settingOf };

// ── the page's filters: they pick one tuning run, the way the results page's filters pick one setting ──
export const FILTERS = [
  { key: 'units', label: 'Units' }, { key: 'layers', label: 'Layers' },
  { key: 'dropout', label: 'Dropout' }, { key: 'lr', label: 'Learning rate' }, { key: 'batch', label: 'Batch' },
] as const;
export type FilterKey = (typeof FILTERS)[number]['key'];

/** a run's value of one filter, as shown */
export function valueOf(r: TuningRun, key: FilterKey): string {
  if (key === 'dropout') return r.dropout.toFixed(3);
  if (key === 'lr') return String(+r.lr.toPrecision(3));
  if (key === 'batch') return r.batch === null ? 'none (whole windows)' : String(r.batch);
  return String(r[key]);
}
const order = (r: TuningRun, key: FilterKey): number =>
  key === 'batch' ? (r.batch ?? 0) : (r[key] as number);

export const runById = (id: string): TuningRun | undefined => RUNS.find((r) => r.id === id);
/** the page opens on the configuration the 0.5 s window uses */
export const DEFAULT_RUN = sourceRun('FE_cell_w50_full')!.id;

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

/** a run's rank among the runs (1 = lowest validation nMAE) */
export const rankOf = (r: TuningRun) => ({ rank: ranked().indexOf(r) + 1, of: RUNS.length });
/** the run the tuning chose (the winner of the history) */
export const isCellWinner = (r: TuningRun) => Object.values(CONFIRM.choice.cell_winners).includes(r.id);
