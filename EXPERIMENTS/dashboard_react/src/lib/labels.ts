// Plain names for the tuning experiment's internal ids (cells and configurations), shared by pages and charts.

/** each tuned history (cell id) as a reader sees it */
export const CELL_NAME: Record<string, string> = {
  w20_full: '0.2 s window', w50_full: '0.5 s window', w100_full: '1 s window', w200_full: '2 s window',
  carry_2s: 'carried, 2 s chunks', carry_5s: 'carried, 5 s chunks', carry_10s: 'carried, 10 s chunks',
};
export const cellName = (cell: string) => CELL_NAME[cell] ?? cell;

/** 'anchor' → 8 × 2 reference, 'd5' → random draw 6, 'f3' → fine run 4 (numbered from 1) */
export function configName(config: string): string {
  if (config === 'anchor') return '8 × 2 reference';
  const m = /^([dfg])(\d+)$/.exec(config);
  if (!m) return config;
  return `${m[1] === 'd' ? 'random draw' : 'fine run'} ${Number(m[2]) + 1}`;
}
