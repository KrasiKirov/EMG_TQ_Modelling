// The raw results tab: the carried 2 s model's and the 0.5 s window's scores and torque curves at every position, for all 8 people
// (curves written by EXPERIMENTS/analysis/raw_waves.py, scores from the study's and the replication's page data).
import raw from '../data/raw-waves.json';
import { makeWaves, type WaveData } from './studyWaves';
import { runsOf, type PersonRuns } from './v2';
import { repRunsOf, REP } from './replication';

/** the 0.5 s reset window first, then the carried 2 s model: their key in raw-waves.json and their setting in the study and in the replication */
export const RAW_MODELS = [
  { key: 'reset', name: 'reset, 0.5 s window', study: 'FE_cell_w50_full', rep: 'RP_w50' },
  { key: 'carried', name: 'carried, 2 s window', study: 'FE_A0', rep: 'RP_A0' },
] as const;
export type RawModel = (typeof RAW_MODELS)[number];

export const RAW_WAVES = makeWaves(raw as unknown as WaveData);

const STUDY_PEOPLE = runsOf(RAW_MODELS[0].study).map((p) => p.subj);
/** the person filter: the study's 6 people, then the new subjects */
export const RAW_PEOPLE = [...STUDY_PEOPLE, ...REP.people];
export const isNewSubject = (subj: string) => REP.people.includes(subj);

const ownRuns = (m: RawModel, subj: string): PersonRuns | undefined =>
  (isNewSubject(subj) ? repRunsOf(m.rep) : runsOf(m.study)).find((p) => p.subj === subj);

/** one model's scores for one person: per position × seed, on the seeds both models have (10–14; the carried model
 * also has 15–19 in the main study), so their best-to-worst ranges cover the same number of seeds */
export function rawRuns(m: RawModel, subj: string): PersonRuns | undefined {
  const x = ownRuns(m, subj);
  const [s0, s1] = RAW_MODELS.map((r) => ownRuns(r, subj)?.seeds);
  if (!x || !s0 || !s1) return x;
  const both = s0.filter((s) => s1.includes(s));
  const keep = x.seeds.map((s, j) => (both.includes(s) ? j : -1)).filter((j) => j >= 0);
  const cut = (g: number[][]) => g.map((row) => keep.map((j) => row[j]));
  return { ...x, seeds: keep.map((j) => x.seeds[j]), mae: cut(x.mae), nmae: cut(x.nmae), r2: cut(x.r2) };
}
