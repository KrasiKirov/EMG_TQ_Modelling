// The sine follow-up's page data (src/data/sine.json and sine-waves.json, written by EXPERIMENTS/analysis/sine.py);
// null until those files exist.
import { makeWaves, type WaveData, type Waves } from './studyWaves';

interface PerSession { mae_nm: Record<string, number>; median_mae_nm: number | null; median_nmae: number | null; from_s: number }
export interface SineData {
  people: string[]; arms: string[]; seeds: number[];
  tolerance_nm: number;
  /** person → normalising scale (Nm): 99th percentile of |A0's session-2 fixed-angle target| */
  scale: Record<string, number>;
  /** replication run → largest |difference| (Nm) from its first predictions; keys are "arm person seed" */
  reproduction: { max_abs_diff_nm: Record<string, number>; not_reproduced: [string, string, number][] };
  /** arm → person → the same runs' session-2 fixed-angle nMAE (median over seeds) */
  fixed_angle_s2: Record<string, Record<string, number>>;
  /** arm → person → "S1" | "S2" */
  sine: Record<string, Record<string, Record<string, PerSession>>>;
  /** person → angle bin edges (rad), halfway between the session-1 fixed angles; outer bins open-ended */
  angle_bin_edges: Record<string, number[]>;
  /** arm → person → bin index → session-2 sine nMAE (median over seeds) */
  by_angle: Record<string, Record<string, Record<string, number>>>;
  /** arm → person → rising / falling nMAE (session 2) */
  by_direction: Record<string, Record<string, { rising?: number; falling?: number }>>;
}

const files = import.meta.glob('../data/sine.json', { eager: true, import: 'default' });
export const SINE = (Object.values(files)[0] ?? null) as SineData | null;

const waveFiles = import.meta.glob('../data/sine-waves.json', { eager: true, import: 'default' });
/** measured torque against the best and worst seed on each person's session-2 sine trial, keyed by replication spec */
export const SINE_WAVES: Waves | null = Object.values(waveFiles)[0] ? makeWaves(Object.values(waveFiles)[0] as WaveData) : null;

/** "−0.39 to −0.25 rad" for bin k of a person's edges (outer bins open-ended) */
export function binLabel(edges: number[], k: number): string {
  const f = (x: number) => `${x < 0 ? '−' : ''}${Math.abs(x).toFixed(2)}`;
  if (k === 0) return `below ${f(edges[0])}`;
  if (k >= edges.length) return `above ${f(edges[edges.length - 1])}`;
  return `${f(edges[k - 1])} to ${f(edges[k])}`;
}
