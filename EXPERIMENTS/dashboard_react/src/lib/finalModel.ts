// The final-models tab: the two final models head to head, matched by seed, on all 8 people (written by
// EXPERIMENTS/analysis/final_model.py). In the data "final" is the carried 2 s model (A0) and "other" the 0.5 s reset
// window; changes are log(carried / 0.5 s), below 0 = the carried model's error is lower.
import raw from '../data/final_model.json';
import { median } from './stats';
import { RAW_MODELS, RAW_PEOPLE, rawRuns } from './rawResults';

export interface FinalPerson {
  person: string;
  group: 'study' | 'new';
  seeds: number[];
  /** median session-2 nMAE over seeds: the carried model and the 0.5 s window */
  final: number;
  other: number;
  change: number;
  seed_changes: number[];
  seeds_final_lower: number;
  positions_final_lower: number;
  positions: number;
}

export interface FinalData {
  models: { final: string; other: string };
  score_from_s: number;
  dropped: { samples: number; of: number };
  bounds: number[];
  people: FinalPerson[];
  all: {
    n: number; mean: number; median: number; final_lower: number;
    p_flip: number; p_wilcoxon: number; p_sign: number;
    ci: [number, number]; tost: Record<string, number>;
    boot_ci: [number, number]; boot_final_lower: number;
    seeds_final_lower: number; seeds: number;
    positions_final_lower: number; positions: number;
    seed_mean: { mean: number; final_lower: number; p_flip: number };
  };
}

export const FINAL = raw as unknown as FinalData;

/** a log ratio as a signed percent change, e.g. "−1.5 %" */
export const pctChange = (log: number, digits = 1) =>
  `${log >= 0 ? '+' : '−'}${Math.abs(Math.expm1(log) * 100).toFixed(digits)} %`;
export const pValue = (p: number) => (p < 0.001 ? '< 0.001' : p.toFixed(3));

// ── R² at every position: the head to head uses nMAE only ──
export interface R2Person {
  person: string;
  /** positions where the carried model's median R² over seeds is the higher one, of all the person's positions */
  higher: number; positions: number;
  /** the person's hardest position (lowest median R² under either model) and each model's median R² there */
  hardest: number; final: number; other: number;
  /** each model's median R² over the person's positions */
  finalMedian: number; otherMedian: number;
  /** the median over positions of (carried R² − 0.5 s R²), and the largest one */
  medianDiff: number; largestDiff: number;
}

/** per person, both final models' session-2 R² by position, median over the seeds both have (10–14) */
export function r2People(): R2Person[] {
  // the carried model against the 0.5 s window, whatever order the tabs list them in
  const fin = RAW_MODELS.find((m) => m.key === 'carried')!, other = RAW_MODELS.find((m) => m.key === 'reset')!;
  return RAW_PEOPLE.flatMap((person) => {
    const a = rawRuns(fin, person), b = rawRuns(other, person);
    if (!a || !b) return [];
    const med = (g: number[][]) => g.map((row) => median(row.filter(Number.isFinite)));
    const ra = med(a.r2), rb = med(b.r2);
    const diff = ra.map((v, i) => v - rb[i]);
    const hard = ra.reduce((w, _, i) => (Math.min(ra[i], rb[i]) < Math.min(ra[w], rb[w]) ? i : w), 0);
    return [{
      person, higher: diff.filter((d) => d > 0).length, positions: ra.length,
      hardest: a.positions[hard], final: ra[hard], other: rb[hard],
      finalMedian: median(ra), otherMedian: median(rb),
      medianDiff: median(diff), largestDiff: Math.max(...diff),
    }];
  });
}

/** the people as the independent units: how many have a positive median R² difference (carried higher), and the exact
 * two-sided sign test */
export function r2SignTest(rows: R2Person[]): { positive: number; n: number; p: number } {
  const n = rows.length, positive = rows.filter((r) => r.medianDiff > 0).length;
  const choose = (k: number) => { let c = 1; for (let i = 1; i <= k; i++) c = (c * (n - k + i)) / i; return c; };
  const k = Math.max(positive, n - positive);
  let tail = 0;
  for (let i = k; i <= n; i++) tail += choose(i);
  return { positive, n, p: Math.min(1, (2 * tail) / 2 ** n) };
}
