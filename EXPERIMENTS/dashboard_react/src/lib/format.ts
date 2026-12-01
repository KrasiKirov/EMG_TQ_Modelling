// Number formatting. ASCII '-' is used for negatives so numbers in the DOM stay machine-readable.

export function fmt(v: number | null | undefined, digits = 2): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '–';
  const s = v.toFixed(digits);
  return s === '-' + (0).toFixed(digits) ? (0).toFixed(digits) : s;
}

/** ankle position label, e.g. "+0.24" or "-0.79" */
export function posLabel(p: number, digits = 2): string {
  const s = p.toFixed(digits);
  return p > 0 ? '+' + s : s;
}

/** a scoring start in seconds, exact to 0.01 s and without padding: 1.99, 9.99, 1 */
export const secs = (v: number): string => String(Math.round(v * 100) / 100);

/** how many seeds a median is over: "5 seeds", or "3–5 seeds" when the counts differ */
export function seedsN(counts: number[]): string {
  const c = counts.filter((n) => n > 0);
  if (!c.length) return 'seeds';
  const lo = Math.min(...c), hi = Math.max(...c);
  return lo === hi ? `${lo} seed${lo === 1 ? '' : 's'}` : `${lo}–${hi} seeds`;
}
