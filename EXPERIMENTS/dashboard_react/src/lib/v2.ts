// The main study: the page's only data. Everything comes from study_v2.json, written by
// EXPERIMENTS/analysis/study_v2_export.py: the final settings, their session-2 scores on confirm's own samples, the
// confirmatory decisions (analysis/confirm.py) and the session-1 validation scores that chose each setting.
import raw from '../data/study_v2.json';
import type { Machine, Versions } from './machine';

type Num = number | null;
interface Net { units: Num; layers: Num; dropout: Num; lr: Num; batch: Num }
interface Setting extends Net {
  title: string; kind: 'A0' | 'cell' | 'sweep'; cell: string | null; model: 'lstm' | 'ridge_lagged';
  window_s: number; state: 'reset' | 'carry' | null; chunk_s: number | null;
  target: 'active' | 'total';
}
interface TrainInfo { best_epoch: Num; epochs: Num; n_params: Num }
interface FinalPerson { positions: number[]; seeds: number[]; mae: Num[][]; nmae: Num[][]; r2: Num[][]; peak: number[]; train_s: Record<string, Num>; train?: Record<string, TrainInfo> }
interface TuningConfig { id: string; seeds: number[]; val_nmae?: Record<string, number>; val_nmae_by_seed?: Record<string, Record<string, number>>;
  val_r2?: Record<string, { positions: number[]; r2: (number | null)[][] }>;
  incomplete?: boolean; params: Net | null }
/** why a decision came out as it did (analysis/stats.reason) and how many people share the median's sign */
interface Why { reason?: 'agree' | 'small median' | 'not all agree'; n_agree?: number; n_people?: number }
interface Compared extends Why { arm: string; comparator: string; effects: Record<string, number>; effect: number; decision: string }
interface Pooled extends Why { lengths?: string[]; per_length?: Record<string, Record<string, number>>; effects?: Record<string, number>; effect?: number; decision: string }
interface Choice { A0: string; cell_winners: Record<string, string>; common_nmae: Record<string, Record<string, number>> }
interface Confirm {
  families: { F1: Record<string, Compared | { decision: string }>; F2: Record<string, Pooled>; F3: Record<string, Compared> };
  limitations: string[]; choice: Choice; provenance_check: { commits: string[]; protocol_hash: string };
  /** D2b: per person, Spearman rho between session-1 validation and session-2 nMAE over the cell winners */
  val_test_agreement: Record<string, number | null>; descriptive: Record<string, Record<string, Record<string, number>>>;
}
interface V2Data {
  commits: Record<string, string[]>;
  tuning: Record<string, Record<string, Record<string, TuningConfig>>>; confirm: Confirm;
  settings: Record<string, Setting>; final: Record<string, Record<string, FinalPerson>>;
  score_from_s: Record<string, Record<string, number>>; score_from: Record<string, Record<string, number>>; versions: Versions[]; machine: Machine | null;
}
const D = raw as unknown as V2Data;

export const CONFIRM = D.confirm;
export const MACHINE = D.machine;
export const VERSIONS = D.versions;
const PEOPLE = ['CH', 'EG', 'HM', 'IES', 'JM', 'YES'].filter((p) => Object.values(D.final).some((f) => f[p]));
/** where a setting's scoring starts after each trial's start (s): 1 s, or its first prediction if later (long windows) */
export const scoreFrom = (id: string): number[] => [...new Set(Object.values(D.score_from[id] ?? {}))].sort((a, b) => a - b);

interface Param { key: string; label: string }
interface Entry { id: string; group: 'v2'; title: string; params: Record<string, string>; target: 'active' | 'total' }

export const DEFAULT = 'FE_A0';
export const PARAMS: Param[] = [
  // in this order the filters narrow each other: a filter offers only the values that were run with the choices above it
  { key: 'state', label: 'Memory' }, { key: 'window', label: 'Window length' },
];
/** each filter's values in display order */
const ORDER: Record<string, string[]> = {
  window: ['0.2 s', '0.5 s', '1 s', '2 s', '5 s', '10 s'],
  state: ['reset', 'carried'],
};

function paramsOf(s: Setting): Record<string, string> {
  return {
    // window length: the reset window, or the window a carried-state run trains on
    window: `${s.state === 'carry' ? s.chunk_s : Math.round(s.window_s * 10) / 10} s`,
    state: s.state === 'carry' ? 'carried' : 'reset',
  };
}

const SETTINGS: Entry[] = Object.entries(D.settings).map(([id, s]) => ({ id, group: 'v2', title: s.title, params: paramsOf(s), target: s.target }));
const BY_ID = new Map(SETTINGS.map((e) => [e.id, e]));
export const has = (id: string) => BY_ID.has(id);
/** every setting in the page data can be picked (A1, A2 and A3 are not exported) */
const PICKABLE = SETTINGS;
export const pickable = (id: string) => PICKABLE.some((e) => e.id === id);
export const entry = (id: string): Entry => BY_ID.get(id) ?? BY_ID.get(DEFAULT)!;
export const settingOf = (id: string): Setting => D.settings[id];

/** settings that match every given filter value */
const matching = (fixed: Record<string, string>) => PICKABLE.filter((e) => Object.entries(fixed).every(([k, v]) => e.params[k] === v));
/** the current setting's values of the filters above `key` */
function above(current: string, key: string): Record<string, string> {
  const now = entry(current).params, out: Record<string, string> = {};
  for (const p of PARAMS) { if (p.key === key) break; out[p.key] = now[p.key]; }
  return out;
}

/** a filter's values in display order; a value is disabled when no run has it together with the filters above */
export function optionsOf(current: string, key: string): { value: string; label: string; disabled: boolean }[] {
  const all = new Set(PICKABLE.map((e) => e.params[key]));
  const fixed = above(current, key);
  return ORDER[key].filter((v) => all.has(v)).map((v) => ({ value: v, label: v, disabled: !matching({ ...fixed, [key]: v }).length }));
}

/** the setting after choosing key = value: the filters above stay, each filter below keeps its value if that was run
 * with the choices so far, otherwise takes its first value that was */
export function pickFor(current: string, key: string, value: string): string {
  const now = entry(current).params;
  const fixed = { ...above(current, key), [key]: value };
  if (!matching(fixed).length) return current;
  const below = PARAMS.slice(PARAMS.findIndex((p) => p.key === key) + 1);
  for (const p of below) {
    const ok = (v: string) => matching({ ...fixed, [p.key]: v }).length > 0;
    fixed[p.key] = ok(now[p.key]) ? now[p.key] : ORDER[p.key].find(ok)!;
  }
  return matching(fixed)[0].id;
}

/** the filters that differ between two settings, as "label: old → new" */
export function changedParams(from: string, to: string, except: string): string[] {
  const a = entry(from), b = entry(to);
  return PARAMS.filter((p) => p.key !== except && a.params[p.key] !== b.params[p.key])
    .map((p) => `${p.label}: ${a.params[p.key]} → ${b.params[p.key]}`);
}

/** every number of seeds per person that any setting's runs have */
export const allSeedCounts = (): number[] => Object.entries(D.final).filter(([id]) => pickable(id)).flatMap(([, f]) => Object.values(f).map((x) => x.seeds.length));

/** one person's runs: values[position][k] for seed seeds[k]; peak |measured target| per position over the scored samples */
export interface PersonRuns { subj: string; positions: number[]; seeds: number[]; mae: number[][]; nmae: number[][]; r2: number[][]; peaks: number[] }
const nums = (g: Num[][]) => g.map((row) => row.map((v) => (v === null ? NaN : v)));

export function runsOf(id: string): PersonRuns[] {
  const f = D.final[id] ?? {};
  return PEOPLE.filter((p) => f[p]).map((subj) => {
    const x = f[subj];
    return { subj, positions: x.positions, seeds: x.seeds, mae: nums(x.mae), nmae: nums(x.nmae), r2: nums(x.r2), peaks: x.peak };
  });
}

/** one person's training times, seconds per seed */
interface PersonTimes { subj: string; seeds: number[]; seconds: number[] }
export function timesOf(id: string): { people: PersonTimes[]; definition: string } {
  const people = runsOf(id).map((p) => {
    const t = Object.entries(D.final[id][p.subj].train_s).filter((x): x is [string, number] => typeof x[1] === 'number')
      .map(([sd, v]) => [Number(sd), v] as const).sort((a, b) => a[0] - b[0]);
    return { subj: p.subj, seeds: t.map((x) => x[0]), seconds: t.map((x) => x[1]) };
  }).filter((p) => p.seeds.length);
  return { people, definition: 'model training only, for one person and one seed' };
}

// ── A0's cell winner is shown as A0 ──────────────────────────────────────────
const A0_CELL = Object.entries(CONFIRM.choice.cell_winners).find(([, v]) => v === CONFIRM.choice.A0)?.[0] ?? null;
/** confirm's run ids → the page's: A0's cell winner is A0 */
const pageId = (id: string) => (A0_CELL && id === `FE_cell_${A0_CELL}` ? DEFAULT : id);

// ── how the setting was chosen (session-1 validation only) ──────────────────
interface RoundRow { round: string; config: string; id: string; params: Net | null; score: number; seeds: number[]; kept: boolean; winner: boolean }
interface CellWinnerRow { cell: string; id: string; title: string; score: number; chosen: boolean }
interface ChoiceInfo { rounds?: RoundRow[]; cellWinners?: CellWinnerRow[]; fixed?: string }
/** a run's score as shown: the mean over people of validation nMAE (the selection used the geometric mean, which keeps the same runs) */
const overPeople = (v: Record<string, number>) => {
  const xs = Object.values(v);
  return xs.reduce((s, x) => s + x, 0) / xs.length;
};
const ROUND: Record<string, string> = { R1: 'coarse', R2: 'fine' };

function roundsOf(cell: string): RoundRow[] {
  const win = CONFIRM.choice.cell_winners[cell];
  return Object.entries(D.tuning[cell] ?? {}).flatMap(([r, cfgs]) => Object.entries(cfgs).map(([name, c]) => ({
    round: ROUND[r] ?? r, config: name, id: c.id, params: c.params, score: c.val_nmae ? overPeople(c.val_nmae) : NaN, seeds: c.seeds,
    kept: c.seeds.length > 1, winner: c.id === win,
  })));
}

export function choiceOf(id: string): ChoiceInfo {
  const s = D.settings[id];
  if (s.kind === 'sweep') return { fixed: s.state === 'carry'
    ? `Window sweep: the carried model's network unchanged, trained in ${s.chunk_s} s windows instead of 2 s; its memory still runs through the whole trial. Not tuned at this length.`
    : `Window sweep: the 0.5 s window's tuned network unchanged, with a ${s.window_s} s window. Not tuned at this length.` };
  const info: ChoiceInfo = { rounds: s.cell ? roundsOf(s.cell) : [] };
  if (s.kind === 'A0') {
    const cn = CONFIRM.choice.common_nmae;
    info.cellWinners = Object.entries(CONFIRM.choice.cell_winners).filter(([, w]) => cn[w]).map(([cell, w]) => {
      const pid = has(`FE_cell_${cell}`) ? `FE_cell_${cell}` : pageId(`FE_cell_${cell}`);
      return { cell, id: w, title: has(pid) ? entry(pid).title.replace(/ \((?:tuning pick|final|runner-up)\)$/, '') : cell, score: overPeople(cn[w]), chosen: w === CONFIRM.choice.A0 };
    }).sort((a, b) => a.score - b.score);
  }
  return info;
}

// ── the tuning experiment and the overfitting check (session-1 validation vs session 2) ──
export interface TuningRun { cell: string; round: string; config: string; id: string; units: number; layers: number; dropout: number; lr: number; batch: number | null;
  /** the coarse and fine rounds' score: mean over people of seed 0's validation nMAE */
  score: number;
  /** the seed check's score (seed-check runs only): mean over people of the median over seeds 0 and 1 */
  check: number | null;
  seeds: number[]; val: Record<string, number>;
  /** person → validation R² per position (ascending angle) × seed */
  r2: Record<string, { positions: number[]; r2: number[][] }> }
/** every tuning run with a complete validation score: 172 configurations over the 16 tuned window cells */
export function tuningRuns(): TuningRun[] {
  return Object.entries(D.tuning).flatMap(([cell, rounds]) => Object.entries(rounds).flatMap(([r, cfgs]) => Object.entries(cfgs)
    .filter(([, c]) => c.val_nmae && c.val_nmae_by_seed?.['0'] && c.params && c.params.units !== null)
    .map(([config, c]) => ({ cell, round: ROUND[r] ?? r, config, id: c.id, units: c.params!.units as number, layers: c.params!.layers as number,
      dropout: c.params!.dropout as number, lr: c.params!.lr as number, batch: c.params!.batch,
      score: overPeople(c.val_nmae_by_seed!['0']), check: c.seeds.length > 1 ? overPeople(c.val_nmae!) : null, seeds: c.seeds, val: c.val_nmae!,
      r2: Object.fromEntries(Object.entries(c.val_r2 ?? {}).map(([p, v]) => [p, { positions: v.positions, r2: v.r2.map((xs) => xs.map((x) => x ?? NaN)) }])) }))));
}
/** the tuning config a setting uses: its cell's winner (A0 uses its cell's winner; a sweep arm the network it reuses) */
export function chosenConfig(id: string): string | null {
  const s = D.settings[id];
  return !s.cell ? null : CONFIRM.choice.cell_winners[s.cell] ?? null;
}
export const isWinner = (configId: string) => Object.values(CONFIRM.choice.cell_winners).includes(configId);
export const kindOf = (id: string) => D.settings[id].kind;
export const cellOf = (id: string) => D.settings[id].cell;

