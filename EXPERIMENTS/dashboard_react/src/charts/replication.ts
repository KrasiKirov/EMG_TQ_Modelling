// ECharts options for the New subjects tab: each seed's session-2 nMAE, the carried model and the 0.5 s window, per person.
import type { EOption } from '../components/EChart';
import type { ChartTokens } from '../theme';
import { alpha } from '../theme';
import { median } from '../lib/stats';
import { REP } from '../lib/replication';
import { binLabel, type SineData } from '../lib/sine';

const axis = (t: ChartTokens) => ({
  axisLine: { lineStyle: { color: t.axis } }, axisTick: { lineStyle: { color: t.axis } },
  axisLabel: { color: t.text, fontSize: 13 }, splitLine: { lineStyle: { color: t.grid } },
  nameTextStyle: { color: t.textMuted, fontSize: 13 },
});

/** per person (x), one dot per seed for the carried model (left) and the 0.5 s window (right); a short bar at each arm's median */
export function seedsOption(t: ChartTokens): EOption {
  const c = REP.comparison;
  const arms = [
    { name: 'carried, 2 s window (final)', scores: c.per_person, color: t.b, dx: -0.15 },
    { name: '0.5 s window (final)', scores: c.comparator_per_person, color: t.a, dx: 0.15 },
  ];
  const series = arms.flatMap((a) => [
    { type: 'scatter', name: a.name, color: alpha(a.color, 0.7), symbolSize: 9, z: 2,
      data: REP.people.flatMap((p, i) => Object.entries(a.scores[p]).map(([seed, v]) => ({ value: [i + a.dx, v], person: p, seed }))) },
    { type: 'scatter', name: `${a.name} median`, color: a.color, symbol: 'rect', symbolSize: [26, 3], z: 3,
      data: REP.people.map((p, i) => ({ value: [i + a.dx, median(Object.values(a.scores[p]))], person: p })) },
  ]);
  return {
    animation: false,
    grid: { left: 8, right: 16, top: 40, bottom: 8, containLabel: true },
    legend: { top: 0, left: 0, data: arms.map((a) => a.name), textStyle: { color: t.text, fontSize: 13 } },
    tooltip: {
      trigger: 'item', backgroundColor: t.tooltipBg, borderColor: t.tooltipBorder, textStyle: { color: t.text, fontSize: 13 },
      formatter: (p: { seriesName: string; value: number[]; data: { person: string; seed?: string } }) =>
        `${p.data.person} · ${p.seriesName}${p.data.seed ? `, seed ${p.data.seed}` : ''}<br/>nMAE ${p.value[1].toFixed(4)}`,
    },
    xAxis: { type: 'value', min: -0.5, max: REP.people.length - 0.5, ...axis(t), splitLine: { show: false },
             axisTick: { show: false }, axisLabel: { color: t.text, fontSize: 13, customValues: REP.people.map((_, i) => i), formatter: (v: number) => REP.people[v] ?? '' } },
    yAxis: { type: 'value', name: 'session-2 nMAE', ...axis(t), axisLine: { show: false }, scale: true },
    series,
  };
}

/** one person's session-2 sine nMAE per angle bin (x, from the most plantarflexed), the carried model and the 0.5 s window */
export function sineAngleOption(t: ChartTokens, sine: SineData, person: string): EOption {
  const edges = sine.angle_bin_edges[person];
  const bins = [...new Set(sine.arms.flatMap((a) => Object.keys(sine.by_angle[a]?.[person] ?? {}).map(Number)))].sort((a, b) => a - b);
  const arms = [{ arm: 'A0', name: 'carried, 2 s window (final)', color: t.b }, { arm: 'w50', name: '0.5 s window (final)', color: t.a }].filter((a) => sine.arms.includes(a.arm));
  return {
    animation: false,
    grid: { left: 8, right: 16, top: 64, bottom: 8, containLabel: true },
    legend: { top: 0, left: 0, data: arms.map((a) => a.name), textStyle: { color: t.text, fontSize: 13 } },
    tooltip: {
      trigger: 'axis', backgroundColor: t.tooltipBg, borderColor: t.tooltipBorder, textStyle: { color: t.text, fontSize: 13 },
      valueFormatter: (v: number) => (Number.isFinite(v) ? v.toFixed(4) : '–'),
    },
    xAxis: { type: 'category', name: 'angle (rad)', nameLocation: 'middle', nameGap: 48, data: bins.map((k) => binLabel(edges, k)), ...axis(t),
             axisLabel: { color: t.text, fontSize: 12, interval: 0, rotate: 30 } },
    yAxis: { type: 'value', name: 'session-2 sine nMAE', ...axis(t), nameTextStyle: { color: t.textMuted, fontSize: 13, align: 'left' },
             axisLine: { show: false }, scale: true },
    series: arms.map((a) => ({
      type: 'line', name: a.name, color: a.color, symbolSize: 7,
      data: bins.map((k) => sine.by_angle[a.arm]?.[person]?.[String(k)] ?? null),
    })),
  };
}
