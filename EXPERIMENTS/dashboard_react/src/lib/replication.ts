// The replication with the new people (src/data/replication.json, written by EXPERIMENTS/analysis/replication.py).
import raw from '../data/replication.json';
import { pct } from './windowSweep';
import { settingOf } from './v2';

type PerSeed = Record<string, number>;
export interface Replication {
  people: string[]; seeds: number[];
  arms: Record<string, { spec: string; from: string; what: string }>;
  comparison: {
    arm: string; comparator: string;
    /** person → seed → A0's session-2 nMAE */
    per_person: Record<string, PerSeed>;
    /** person → log(median A0 / median comparator) */
    effects: Record<string, number>;
    effect: number;
    decision: string;
    reason?: string; n_agree?: number; n_people?: number;
    /** person → [min, max] of the per-seed log effects */
    seed_range: Record<string, [number, number]>;
    /** person → seed → the comparator's session-2 nMAE */
    comparator_per_person: Record<string, PerSeed>;
  };
  a0: { median_nmae: Record<string, number> };
  /** person → 99th percentile of |A0's session-2 target| (Nm) */
  scale: Record<string, number>;
  min_effect: number;
  /** per arm (spec) and person, the Runs tab's per-position scores; each arm on its own samples */
  page: {
    final: Record<string, Record<string, { positions: number[]; seeds: number[]; mae: Num[][]; nmae: Num[][]; r2: Num[][]; peak: number[]; train_s: Record<string, Num> }>>;
    score_from: Record<string, Record<string, number>>;
    commits: Record<string, string[]>;
  };
}
type Num = number | null;
export const REP = raw as unknown as Replication;

const WORDS = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten'];

/** the note under the per-person table: n people, and how often an all-agree rule is met by chance (2^(1-n)) */
export function chanceNote(n: number): string {
  const d = 2 ** (n - 1);
  const often = d === 1 ? 'every time' : d === 2 ? 'half the time' : `1 time in ${d}`;
  return `With ${n} people this is ${WORDS[n] ?? n} cases, not a test: the study's all-agree rule would be met by chance ${often}.`;
}

export interface ReplicationRow { person: string; a0: number; a0Nm: number; a0Seeds: [number, number]; effect: number; seedRange: [number, number] }

/** one row per new person: A0's median session-2 nMAE and its seed range, the change to the 0.5 s window (%), and that change's seed range (log) */
export function replicationRows(): ReplicationRow[] {
  return REP.people.map((person) => {
    const seeds = Object.values(REP.comparison.per_person[person]);
    return {
      person,
      a0: REP.a0.median_nmae[person],
      a0Nm: REP.a0.median_nmae[person] * REP.scale[person],
      a0Seeds: [Math.min(...seeds), Math.max(...seeds)],
      effect: (Math.exp(REP.comparison.effects[person]) - 1) * 100,
      seedRange: REP.comparison.seed_range[person],
    };
  });
}

/** one line under the table: the decision, the median change against the 0.5 s window and how many people had A0 lower */
export function outcomeText(): string {
  const c = REP.comparison;
  const n = REP.people.length;
  const lower = REP.people.filter((p) => c.effects[p] < 0).length;
  const small = Math.abs(c.effect) < REP.min_effect ? `, under the ${Math.round(REP.min_effect * 100)} % the study requires` : '';
  return `Result: ${c.decision}. The median change is ${pct(c.effect)}${small}, and the carried model had the lower error for ${lower} of ${n} people.`;
}

/** the two replication settings, as the Runs tab's filters name them (state, window) and the setting's name */
export const REP_SETTINGS = [
  { spec: 'RP_A0', state: 'carried', window: '2 s', title: 'carried, 2 s window' },
  { spec: 'RP_w50', state: 'reset', window: '0.5 s', title: 'reset, 0.5 s window' },
];

/** "64 units × 1 layer": the network of a replication spec, read from the main-study spec it copies unchanged */
export function repNetText(spec: string): string {
  const arm = Object.values(REP.arms).find((a) => a.spec === spec);
  const s = arm ? settingOf(arm.from) : undefined;
  return s && s.units !== null && s.layers !== null ? `${s.units} units × ${s.layers} layer${s.layers === 1 ? '' : 's'}` : '';
}

const nums = (g: Num[][]) => g.map((row) => row.map((v) => (v === null ? NaN : v)));
/** one arm's runs per person (the Runs tab's PersonRuns) */
export function repRunsOf(spec: string) {
  const f = REP.page.final[spec] ?? {};
  return REP.people.filter((p) => f[p]).map((subj) => {
    const x = f[subj];
    return { subj, positions: x.positions, seeds: x.seeds, mae: nums(x.mae), nmae: nums(x.nmae), r2: nums(x.r2), peaks: x.peak };
  });
}

/** one arm's training times per person, seconds per seed */
export function repTimesOf(spec: string) {
  return repRunsOf(spec).map((p) => {
    const t = Object.entries(REP.page.final[spec][p.subj].train_s).filter((x): x is [string, number] => typeof x[1] === 'number')
      .map(([sd, v]) => [Number(sd), v] as const).sort((a, b) => a[0] - b[0]);
    return { subj: p.subj, seeds: t.map((x) => x[0]), seconds: t.map((x) => x[1]) };
  }).filter((p) => p.seeds.length);
}
