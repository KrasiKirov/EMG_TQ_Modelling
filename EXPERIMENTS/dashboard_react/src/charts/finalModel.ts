// Chart of the final-model tab: each person's change (the final carried 2 s model against the 0.5 s reset window) with the equivalence margins.
import type { EOption } from '../components/EChart';
import type { ChartTokens } from '../theme';
import type { FinalData } from '../lib/finalModel';

const P = (log: number) => Math.expm1(log) * 100;
const signed = (v: number) => `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(1)} %`;
/** the x axis runs from −LIM to +LIM %; a seed beyond it is drawn at the edge as an arrow */
export const LIM = 40;

/** one row per person (dot: median over seeds; small dots: single seeds), then the mean over people with its exact
 * 95 % interval; shaded: within ±10 % and ±5 % */
export function changeOption(d: FinalData, t: ChartTokens): EOption {
  const rows = [
    ...d.people.map((p) => ({ name: p.person, mid: P(p.change), seeds: p.seed_changes.map(P), seedIds: p.seeds })),
    { name: `Mean, ${d.all.n} people`, mid: P(d.all.mean), seeds: [] as number[], seedIds: [] as number[] },
  ];
  const last = rows.length - 1;
  const ci = d.all.ci.map(P);
  const [b5, b10] = d.bounds.map((b) => b * 100);
  const seedDots = rows.flatMap((r, i) => r.seeds.map((v, k) => {
    const off = Math.abs(v) > LIM;
    return { value: [off ? Math.sign(v) * LIM : v, i], v, seed: r.seedIds[k], name: r.name,
      symbol: off ? 'triangle' : 'circle', symbolRotate: off ? (v > 0 ? -90 : 90) : 0, symbolSize: off ? 10 : 6 };
  }));
  const tip = (p: { seriesName: string; data: { v?: number; seed?: number; name?: string; value: number[] } }) => {
    if (p.seriesName === 'seed') return `${p.data.name}, seed ${p.data.seed}: <b>${signed(p.data.v!)}</b>`;
    const i = p.data.value[1];
    return i === last ? `${rows[i].name}: <b>${signed(rows[i].mid)}</b><br/>exact 95 % interval ${signed(ci[0])} to ${signed(ci[1])}`
      : `${rows[i].name}: <b>${signed(rows[i].mid)}</b> (median over ${rows[i].seeds.length} seeds)`;
  };
  return {
    animation: false,
    grid: { left: 8, right: 20, top: 12, bottom: 44, containLabel: true },
    tooltip: { trigger: 'item', backgroundColor: t.tooltipBg, borderColor: t.tooltipBorder, textStyle: { color: t.text, fontSize: 13 }, formatter: tip },
    xAxis: {
      type: 'value', min: -LIM, max: LIM, interval: 10, name: 'nMAE of the carried 2 s model against the 0.5 s reset window (% change)',
      nameLocation: 'middle', nameGap: 28, axisLine: { lineStyle: { color: t.axis } },
      axisLabel: { color: t.text, fontSize: 12, formatter: (v: number) => `${v > 0 ? '+' : ''}${v}` },
      splitLine: { lineStyle: { color: t.grid } }, nameTextStyle: { color: t.textMuted, fontSize: 13 },
    },
    yAxis: { type: 'category', data: rows.map((r) => r.name), inverse: true, axisLine: { lineStyle: { color: t.axis } },
      axisTick: { show: false }, axisLabel: { color: t.text, fontSize: 12 } },
    series: [
      {
        // the mean's interval, the margins and the zero line
        type: 'custom', silent: true, z: 2, data: [[last, ci[0], ci[1]]],
        renderItem: (_: unknown, api: { value: (i: number) => number; coord: (p: number[]) => number[] }) => {
          const i = api.value(0), lo = api.coord([api.value(1), i]), hi = api.coord([api.value(2), i]), h = 6;
          const style = { stroke: t.ink, lineWidth: 2 };
          return { type: 'group', children: [
            { type: 'line', shape: { x1: lo[0], y1: lo[1], x2: hi[0], y2: hi[1] }, style },
            { type: 'line', shape: { x1: lo[0], y1: lo[1] - h, x2: lo[0], y2: lo[1] + h }, style },
            { type: 'line', shape: { x1: hi[0], y1: hi[1] - h, x2: hi[0], y2: hi[1] + h }, style },
          ] };
        },
        markArea: { silent: true, data: [
          [{ xAxis: -b10, itemStyle: { color: 'rgba(30, 127, 69, 0.07)' } }, { xAxis: b10 }],
          [{ xAxis: -b5, itemStyle: { color: 'rgba(30, 127, 69, 0.09)' } }, { xAxis: b5 }],
        ] },
        markLine: { silent: true, symbol: 'none', label: { show: false }, lineStyle: { color: t.textMuted, type: 'solid', width: 1 },
          data: [{ xAxis: 0 }] },
      },
      { type: 'scatter', name: 'seed', z: 3, data: seedDots, itemStyle: { color: t.a, opacity: 0.35 } },
      {
        type: 'scatter', name: 'median', z: 4,
        data: rows.map((r, i) => ({ value: [r.mid, i], symbol: i === last ? 'diamond' : 'circle', symbolSize: i === last ? 15 : 11,
          itemStyle: { color: i === last ? t.ink : t.a, borderColor: t.surface, borderWidth: 1.5 } })),
      },
    ],
  };
}
