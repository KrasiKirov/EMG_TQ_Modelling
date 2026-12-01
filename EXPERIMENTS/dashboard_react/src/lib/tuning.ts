// The hyperparameter tuning tab: each candidate's tuning runs (session-1 validation), the filters that pick one,
// and its final values. Everything comes from the page data through lib/v2.ts.
import { chosenConfig, CONFIRM, settingOf, tuningRuns, type TuningRun } from './results';

export { settingOf };

/** the two final models the tab can show: their tuning cell and their final setting */
export const MODELS = {
  reset: { cell: 'w50_full', setting: 'FE_cell_w50_full', label: 'Reset 0.5 s window', kind: 'Reset window', name: '0.5 s window' },
  carried: { cell: 'carry_2s', setting: 'FE_A0', label: 'Carried state, 2 s window', kind: 'Carried state', name: 'carried model' },
} as const;
export type ModelKey = keyof typeof MODELS;

const ALL: TuningRun[] = tuningRuns();

/** every completed tuning run of one model */
export const runsOfModel = (m: ModelKey): TuningRun[] => ALL.filter((r) => r.cell === MODELS[m].cell);
/** the model a tuning run belongs to */
export const modelOf = (r: TuningRun): ModelKey => (r.cell === MODELS.carried.cell ? 'carried' : 'reset');

/** the tuning run a model's values come from */
export const sourceRun = (id: string): TuningRun | undefined => ALL.find((r) => r.id === chosenConfig(id));
/** the run the tab opens on for a model: the configuration it uses */
export const defaultRun = (m: ModelKey): TuningRun => sourceRun(MODELS[m].setting)!;

/** a run by id, among both models' runs */
export const runById = (id: string): TuningRun | undefined => ALL.find((r) => r.id === id);

/** a model's runs, best (lowest validation score) first */
export const ranked = (m: ModelKey): TuningRun[] => [...runsOfModel(m)].sort((a, b) => a.score - b.score);

// ── the page's filters: they pick one tuning run, the way the results page's filters pick one setting ──
export const FILTERS = [
  { key: 'units', label: 'Units' }, { key: 'layers', label: 'Layers' },
  { key: 'dropout', label: 'Dropout' }, { key: 'lr', label: 'Learning rate' }, { key: 'batch', label: 'Batch' },
] as const;
export type FilterKey = (typeof FILTERS)[number]['key'];
/** the filters a model has: the carried model has no batch size */
export const filtersOf = (m: ModelKey) => FILTERS.filter((f) => m === 'reset' || f.key !== 'batch');

/** a run's value of one filter, as shown */
export function valueOf(r: TuningRun, key: FilterKey): string {
  if (key === 'dropout') return r.dropout.toFixed(3);
  if (key === 'lr') return String(+r.lr.toPrecision(3));
  if (key === 'batch') return r.batch === null ? '–' : String(r.batch);
  return String(r[key]);
}
const order = (r: TuningRun, key: FilterKey): number =>
  key === 'batch' ? (r.batch ?? 0) : (r[key] as number);

const matching = (runs: TuningRun[], fixed: Partial<Record<FilterKey, string>>) =>
  runs.filter((r) => Object.entries(fixed).every(([k, v]) => valueOf(r, k as FilterKey) === v));
function above(current: TuningRun, key: FilterKey): Partial<Record<FilterKey, string>> {
  const out: Partial<Record<FilterKey, string>> = {};
  for (const f of FILTERS) { if (f.key === key) break; out[f.key] = valueOf(current, f.key); }
  return out;
}
/** a filter's values in order; disabled when no run has it together with the filters above */
export function runOptions(current: TuningRun, key: FilterKey): { value: string; label: string; disabled: boolean }[] {
  const runs = runsOfModel(modelOf(current));
  const seen = new Map<string, number>();
  for (const r of runs) seen.set(valueOf(r, key), order(r, key));
  const fixed = above(current, key);
  return [...seen.entries()].sort((a, b) => a[1] - b[1])
    .map(([v]) => ({ value: v, label: v, disabled: !matching(runs, { ...fixed, [key]: v }).length }));
}
/** the run after choosing key = value: filters above stay, each one below keeps its value if possible, else the best-scoring run's */
export function pickRun(current: TuningRun, key: FilterKey, value: string): TuningRun {
  const runs = runsOfModel(modelOf(current));
  const fixed: Partial<Record<FilterKey, string>> = { ...above(current, key), [key]: value };
  if (!matching(runs, fixed).length) return current;
  const below = FILTERS.slice(FILTERS.findIndex((f) => f.key === key) + 1);
  for (const f of below) {
    const mine = valueOf(current, f.key);
    if (matching(runs, { ...fixed, [f.key]: mine }).length) { fixed[f.key] = mine; continue; }
    const best = [...matching(runs, fixed)].sort((a, b) => a.score - b.score)[0];
    fixed[f.key] = valueOf(best, f.key);
  }
  return matching(runs, fixed)[0];
}

/** a run's rank among its model's runs (1 = lowest validation nMAE) */
export function rankOf(r: TuningRun) {
  const all = ranked(modelOf(r));
  return { rank: all.indexOf(r) + 1, of: all.length };
}
/** the run the tuning chose for its model */
export const isCellWinner = (r: TuningRun) => Object.values(CONFIRM.choice.cell_winners).includes(r.id);
