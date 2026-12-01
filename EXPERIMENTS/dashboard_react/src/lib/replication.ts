// The replication with the new people (src/data/replication.json, written by EXPERIMENTS/analysis/replication.py).
import raw from '../data/replication.json';
import { settingOf } from './v2';
import { median } from './stats';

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

export interface ReplicationRow {
  person: string;
  /** median over seeds of session-2 nMAE on the samples both models predict, and the same in Nm */
  carried: number; reset: number; carriedNm: number; resetNm: number;
}

/** one row per new subject: each model's median session-2 nMAE and MAE */
export function replicationRows(): ReplicationRow[] {
  const c = REP.comparison;
  return REP.people.map((person) => {
    const carried = median(Object.values(c.per_person[person])), reset = median(Object.values(c.comparator_per_person[person]));
    return { person, carried, reset, carriedNm: carried * REP.scale[person], resetNm: reset * REP.scale[person] };
  });
}

/** the two replication settings, as the Runs tab's filters name them (state, window) and the setting's name */
export const REP_SETTINGS = [
  { spec: 'RP_w50', state: 'reset', window: '0.5 s', title: 'reset, 0.5 s window' },
  { spec: 'RP_A0', state: 'carried', window: '2 s', title: 'carried, 2 s window' },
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
