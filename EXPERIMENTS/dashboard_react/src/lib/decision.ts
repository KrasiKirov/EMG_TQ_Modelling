// How a comparison's decision is worded for readers, and how many people's seed ranges exclude no change.
interface Labelled { decision: string; reason?: string; n_agree?: number; n_people?: number; effect: number }

/** "better" / "worse" as is; "no clear difference" says whether the median was small or people disagreed */
export function decisionLabel(c: Labelled): string {
  if (c.reason === 'small median') return 'no clear difference (median under 5 %)';
  if (c.reason === 'not all agree') return `not consistent: ${c.n_agree} of ${c.n_people} ${c.effect > 0 ? 'worse' : 'better'}`;
  return c.decision;
}

/** people whose [min, max] over seeds lies entirely on the side of the median effect */
export function beyondSeedSpread(c: { effect: number; seed_range?: Record<string, [number, number]> | null }): number {
  if (!c.seed_range || c.effect === 0) return 0;
  return Object.values(c.seed_range).filter(([lo, hi]) => (c.effect > 0 ? lo > 0 : hi < 0)).length;
}
