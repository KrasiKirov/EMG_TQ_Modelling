// The window sweep (EXPERIMENTS/protocol/window_sweep.json), written by EXPERIMENTS/analysis/window_sweep.py:
// families WS1-WS3 on session 2, every arm on one shared start, run time,
// and the 10 s learning rate / 3 follow-up. Effects are log(median arm / median comparator) per person.
import raw from '../data/window_sweep.json';
import { median } from './stats';
import { seedsN } from './format';
import { beyondSeedSpread, decisionLabel } from './decision';

type Seeds = Record<string, number>;
export interface Compared {
  arm: string; comparator: string; per_person: Record<string, Seeds>; effects: Record<string, number>; effect: number;
  ci: [number, number, number] | null; decision: string; score_from_s: Record<string, number>;
  reason?: 'agree' | 'small median' | 'not all agree'; n_agree?: number; n_people?: number; seed_range?: Record<string, [number, number]>;
}
interface Followup {
  person: string; seeds: number[]; score_from_s: number; nmae: Record<'lr3' | 'w1000', Seeds>;
  median_nmae: Record<'lr3' | 'w1000', number>; diverged: Record<'lr3' | 'w1000', number>;
}
interface Deviation { date: string; what: string; seen: string; decided_by: string }
interface Sweep {
  families: { WS1: Record<string, Compared>; WS2: Record<string, Compared>; WS3: Record<string, Compared> };
  lengths_s: Record<string, number>; score_from_s: Record<string, number>; descriptive: Record<string, Record<string, Seeds>>;
  diverged: Record<string, { n: number; of: number; runs: [string, number, number][] }>;
  runtime: Record<string, { median_min: number; median_updates: number | null }>;
  followup: Followup | null; decision_rule: string; sources: Record<string, [string, number][]>; deviations: Deviation[]; limitations: string[];
}
export const WS = raw as unknown as Sweep;

export const RESET = ['w50', 'w100', 'w200', 'w500', 'w1000'];
export const CARRY = ['carry50', 'carry100', 'carry200', 'carry500', 'carry1000'];
export const PEOPLE = Object.keys(WS.descriptive.w50);
/** the sweep arm a page setting is (its runs are among the arm's sources: FE_win_*, the 0.5 s window, the carried model), else null */
export const armOf = (id: string): string | null => Object.entries(WS.sources).find(([, lst]) => lst.some(([e]) => e === id))?.[0] ?? null;
export const SHARED_FROM = Math.max(...Object.values(WS.score_from_s));

const secs = (a: string) => `${WS.lengths_s[a]} s`;
/** "reset, 0.5 s window (final)" / "carried, 2 s window (final)": the two final models; a carried arm keeps its memory through the trial */
export const armLabel = (a: string) => (a.startsWith('carry') ? `carried, ${secs(a)} window${a === 'carry200' ? ' (final)' : ''}`
  : `reset, ${secs(a)} window${a === 'w50' ? ' (final)' : ''}`);
/** log effect as a signed percentage */
export const pct = (log: number) => `${log >= 0 ? '+' : '−'}${Math.abs(Math.expm1(log) * 100).toFixed(1)} %`;

/** per person, the median over seeds of an arm's nMAE on the shared start */
export const personMedian = (arm: string, p: string) => median(Object.values(WS.descriptive[arm][p]));

const ARMS = [...RESET, ...CARRY];
const lowest = (score: (a: string) => number) => ARMS.reduce((b, a) => (score(a) < score(b) ? a : b));

/** how consistently an arm has the lowest median over people: seed by seed (that seed's nMAE per person), and over every
 * resample of the people with replacement (6^6 = 46,656, each person's median over seeds), counted exactly */
export interface RankCheck { seeds: number; firstSeeds: number; top3Seeds: number; resamples: number; firstShare: number; nextBest: { arm: string; share: number } }
let rankMemo: Record<string, RankCheck> | null = null;
export function rankCheck(arm: string): RankCheck {
  if (!rankMemo) {
    const seeds = Object.keys(WS.descriptive.w50[PEOPLE[0]]);
    const firstSeeds: Record<string, number> = {}, top3Seeds: Record<string, number> = {};
    for (const s of seeds) {
      const m = (a: string) => median(PEOPLE.map((p) => WS.descriptive[a][p][s]));
      const order = [...ARMS].sort((a, b) => m(a) - m(b));
      firstSeeds[order[0]] = (firstSeeds[order[0]] ?? 0) + 1;
      for (const a of order.slice(0, 3)) top3Seeds[a] = (top3Seeds[a] ?? 0) + 1;
    }
    const pm = Object.fromEntries(ARMS.map((a) => [a, PEOPLE.map((p) => personMedian(a, p))]));
    const n = PEOPLE.length, total = n ** n, first: Record<string, number> = {};
    const idx = new Array<number>(n).fill(0);
    for (let k = 0; k < total; k++) {
      let r = k;
      for (let i = 0; i < n; i++) { idx[i] = r % n; r = Math.floor(r / n); }
      const w = lowest((a) => median(idx.map((i) => pm[a][i])));
      first[w] = (first[w] ?? 0) + 1;
    }
    rankMemo = Object.fromEntries(ARMS.map((a) => {
      const others = ARMS.filter((b) => b !== a).sort((x, y) => (first[y] ?? 0) - (first[x] ?? 0));
      return [a, { seeds: seeds.length, firstSeeds: firstSeeds[a] ?? 0, top3Seeds: top3Seeds[a] ?? 0, resamples: total,
        firstShare: (first[a] ?? 0) / total, nextBest: { arm: others[0], share: (first[others[0]] ?? 0) / total } }];
    }));
  }
  return rankMemo[arm];
}


const list = (xs: string[]) => (xs.length <= 1 ? xs.join('') : `${xs.slice(0, -1).join(', ')} and ${xs[xs.length - 1]}`);
const lens = (cs: Compared[], pick: (c: Compared) => string) => list(cs.map((c) => secs(pick(c))));

/** the sweep's answer in words: decisions only, no percentages (same rules as the main study's headline) */
export function sweepHeadline(): string[] {
  const out: string[] = [];
  const by = (f: 'WS1' | 'WS2' | 'WS3', d: string) => Object.values(WS.families[f]).filter((c) => c.decision === d);
  const ws1w = by('WS1', 'worse'), ws1n = by('WS1', 'no clear difference');
  // arms grouped by their label, so each reads with its own label: "1 s and 2 s: <label>"
  const groups = (cs: Compared[], pick: (c: Compared) => string) => [...new Set(cs.map(decisionLabel))]
    .map((l) => ({ label: l, arms: lens(cs.filter((c) => decisionLabel(c) === l), pick) }));
  // how firm each "worse" is: people whose every seed is worse than the comparator's median over seeds
  const firmness = (c: Compared) => `${secs(c.arm)}: ${beyondSeedSpread(c)} of ${c.n_people ?? PEOPLE.length} people with every seed worse than the 0.5 s window's median`;
  if (ws1w.length) out.push(`Reset windows, with the learning rate tuned for 0.5 s: ${lens(ws1w, (c) => c.arm)} were worse than 0.5 s`
    + ` for all 6 people at the median over ${seedsN(ws1w.flatMap((c) => Object.values(c.per_person).map((s) => Object.keys(s).length)))} (${ws1w.map(firmness).join('; ')})`
    + (ws1n.length ? `; ${groups(ws1n, (c) => c.arm).map((g) => `${g.arms}: ${g.label}`).join('; ')}.` : '.'));
  const ws2 = Object.values(WS.families.WS2);
  if (ws2.every((c) => c.decision === 'no clear difference')) {
    const g = groups(ws2, (c) => c.arm);
    out.push(g.length === 1 && g[0].label === 'no clear difference'
      ? `Carried state: ${g[0].arms} windows, no clear difference from the carried 2 s.`
      : `Carried state against the carried 2 s: ${g.map((x) => `${x.arms} windows, ${x.label}`).join('; ')}.`);
  }
  const ws3b = by('WS3', 'better'), ws3n = by('WS3', 'no clear difference');
  if (ws3b.length) out.push(`At ${lens(ws3b, (c) => c.comparator)}, carried state trained in windows of that length beat a reset window of that length`
    + (ws3n.length ? `; ${groups(ws3n, (c) => c.comparator).map((g) => `at ${g.arms}, ${g.label}`).join('; ')}.` : '.'));
  return out;
}
