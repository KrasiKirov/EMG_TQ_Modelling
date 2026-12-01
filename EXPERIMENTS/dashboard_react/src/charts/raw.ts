// Chart of the raw results tab: one score against ankle position, the carried 2 s model and the 0.5 s window.
import type { EOption } from '../components/EChart';
import type { ChartTokens } from '../theme';
import { median } from '../lib/stats';
import { posLabel } from '../lib/format';

/** values: per position, one score per seed; nm: the same seeds' MAE in Nm, shown in the tooltip */
export interface PositionSeries { name: string; color: string; positions: number[]; values: number[][]; nm?: number[][] }

const axis = (t: ChartTokens) => ({
  axisLine: { lineStyle: { color: t.axis } }, axisTick: { lineStyle: { color: t.axis } },
  axisLabel: { color: t.text, fontSize: 12 }, splitLine: { lineStyle: { color: t.grid } },
  nameTextStyle: { color: t.textMuted, fontSize: 13 },
});

/** per position (evenly spaced, labelled in rad): each model's median over seeds as a point, the best to the worst seed as whiskers */
export function positionOption(series: PositionSeries[], yName: string, digits: number, t: ChartTokens): EOption {
  const positions = series[0]?.positions ?? [];
  const finite = (xs: number[]) => xs.filter(Number.isFinite);
  const dx = (i: number) => (i - (series.length - 1) / 2) * 0.14;
  const out: unknown[] = series.flatMap((s, i) => [
    { type: 'line', name: s.name, color: s.color, symbol: 'circle', symbolSize: 9, lineStyle: { width: 1.5, opacity: 0.6 }, z: 4,
      itemStyle: { color: s.color, borderColor: t.surface, borderWidth: 1.5 },
      data: s.values.map((v, k) => {
        const xs = finite(v);
        const nm = finite(s.nm?.[k] ?? []);
        return { value: [k + dx(i), xs.length ? median(xs) : NaN], lo: Math.min(...xs), hi: Math.max(...xs), n: xs.length,
          nm: nm.length ? median(nm) : undefined };
      }) },
    { type: 'custom', name: s.name, z: 3, silent: true, encode: { x: 0, y: [1, 2] },
      data: s.values.map((v, k) => { const xs = finite(v); return xs.length > 1 ? [k + dx(i), Math.min(...xs), Math.max(...xs)] : null; })
        .filter((x): x is number[] => x !== null),
      renderItem: (_: unknown, api: { value: (i: number) => number; coord: (p: number[]) => number[] }) => {
        const x = api.value(0), lo = api.coord([x, api.value(1)]), hi = api.coord([x, api.value(2)]), w = 4;
        const style = { stroke: s.color, lineWidth: 1.5 };
        return { type: 'group', children: [
          { type: 'line', shape: { x1: lo[0], y1: lo[1], x2: hi[0], y2: hi[1] }, style },
          { type: 'line', shape: { x1: lo[0] - w, y1: lo[1], x2: lo[0] + w, y2: lo[1] }, style },
          { type: 'line', shape: { x1: hi[0] - w, y1: hi[1], x2: hi[0] + w, y2: hi[1] }, style },
        ] };
      } },
  ]);
  return {
    animation: false,
    grid: { left: 8, right: 12, top: 56, bottom: 40, containLabel: true },
    legend: { top: 0, left: 0, data: series.map((s) => s.name), textStyle: { color: t.text, fontSize: 13 }, itemGap: 18 },
    tooltip: {
      trigger: 'item', backgroundColor: t.tooltipBg, borderColor: t.tooltipBorder, textStyle: { color: t.text, fontSize: 13 },
      formatter: (p: { seriesName: string; data: { value: number[]; lo: number; hi: number; n: number; nm?: number } }) => {
        const k = Math.round(p.data.value[0]);
        return `${p.seriesName} · ${posLabel(positions[k], 3)} rad<br/>median over ${p.data.n} seeds: <b>${p.data.value[1].toFixed(digits)}</b>`
          + (p.data.nm !== undefined ? ` (${p.data.nm.toFixed(2)} Nm)` : '')
          + (p.data.n > 1 ? `<br/>seeds: ${p.data.lo.toFixed(digits)} to ${p.data.hi.toFixed(digits)}` : '');
      },
    },
    xAxis: { type: 'value', min: -0.5, max: positions.length - 0.5, name: 'ankle position (rad)', nameLocation: 'middle', nameGap: 28, ...axis(t),
      splitLine: { show: false },
      axisTick: { lineStyle: { color: t.axis }, customValues: positions.map((_, k) => k) },
      axisLabel: { color: t.text, fontSize: 12, customValues: positions.map((_, k) => k), formatter: (v: number) => (positions[v] === undefined ? '' : posLabel(positions[v], 2)) } },
    yAxis: { type: 'value', name: yName, nameLocation: 'end', nameGap: 12, scale: true, ...axis(t),
      nameTextStyle: { color: t.textMuted, fontSize: 13, align: 'left' } },
    series: out,
  };
}
