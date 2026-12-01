// The window sweep (EXPERIMENTS/protocol/window_sweep.json), written by EXPERIMENTS/analysis/window_sweep.py:
// families WS1-WS3 on session 2, every arm on one shared start, run time,
// and the 10 s learning rate / 3 follow-up. Effects are log(median arm / median comparator) per person.
import raw from '../data/window_sweep.json';
import { median } from './stats';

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

export const RESET = ['w20', 'w50', 'w100', 'w200', 'w500', 'w1000'];   // w20: extra arm (deviation of 1 Dec)
export const CARRY = ['carry50', 'carry100', 'carry200', 'carry500', 'carry1000'];
export const PEOPLE = Object.keys(WS.descriptive.w50);
export const SHARED_FROM = Math.max(...Object.values(WS.score_from_s));

const secs = (a: string) => `${WS.lengths_s[a]} s`;
/** "carried, 2 s window", "reset, 0.5 s window": a carried arm keeps its memory through the trial */
export const armLabel = (a: string) => (a.startsWith('carry') ? `carried, ${secs(a)} window`
  : `reset, ${secs(a)} window`);
/** log effect as a signed percentage */
export const pct = (log: number) => `${log >= 0 ? '+' : '−'}${Math.abs(Math.expm1(log) * 100).toFixed(1)} %`;

/** per person, the median over seeds of an arm's nMAE on the shared start */
export const personMedian = (arm: string, p: string) => median(Object.values(WS.descriptive[arm][p]));
