// Charts of the tuning experiment (session-1 validation) and the overfitting check (validation vs session 2).
import type { EOption } from '../components/EChart';
import type { ChartTokens } from '../theme';
import type { TuningRun } from '../lib/v2';
import { cellName, configName } from '../lib/labels';

const sizeKey = (r: TuningRun) => `${r.units}×${r.layers}`;
const axis = (t: ChartTokens) => ({
  axisLine: { lineStyle: { color: t.axis } }, axisTick: { lineStyle: { color: t.axis } },
  axisLabel: { color: t.text, fontSize: 13 }, splitLine: { lineStyle: { color: t.grid } },
  nameTextStyle: { color: t.textMuted, fontSize: 13 },
});
const tooltip = (t: ChartTokens) => ({ trigger: 'item', confine: true, backgroundColor: t.tooltipBg, borderColor: t.tooltipBorder, textStyle: { color: t.text, fontSize: 13 } });
/** a fixed small offset per run so points of one size do not sit on top of each other */
const jitter = (i: number) => ((i * 0.618034) % 1 - 0.5) * 0.5;
const runTip = (r: TuningRun) => `<b>${cellName(r.cell)} · ${configName(r.config)}</b><br/>${sizeKey(r)}, dropout ${r.dropout.toFixed(3)}, learning rate ${r.lr.toPrecision(2)}${r.batch ? `, batch ${r.batch}` : ''}<br/>validation nMAE ${r.score.toFixed(4)}`;


export type Factor = 'units' | 'layers' | 'dropout' | 'lr' | 'batch';
/** values a categorical hyperparameter could take in the search */
export const FACTOR_LEVELS: Partial<Record<Factor, number[]>> = { units: [8, 16, 32, 64], layers: [1, 2], batch: [32, 64, 128] };

/** validation nMAE against one hyperparameter: every tuning run in grey, this setting's runs in colour, the config it uses ringed */
export function factorOption(runs: TuningRun[], key: Factor, isMine: (r: TuningRun) => boolean, isPick: (r: TuningRun) => boolean, t: ChartTokens): EOption {
  const levels = FACTOR_LEVELS[key];
  const shown = runs.filter((r) => r[key] !== null && r[key] !== undefined);
  const x = (r: TuningRun) => (levels ? levels.indexOf(r[key] as number) + jitter(runs.indexOf(r)) * 0.6 : (r[key] as number));
  const pt = (r: TuningRun) => ({ value: [x(r), r.score], run: r });
  const other = shown.filter((r) => !isMine(r)), mine = shown.filter(isMine);
  const pick = shown.filter(isPick);
  const cat = levels ? { min: -0.5, max: levels.length - 0.5,
    axisTick: { customValues: levels.map((_, i) => i), lineStyle: { color: t.axis } },
    axisLabel: { customValues: levels.map((_, i) => i), color: t.text, fontSize: 13, formatter: (v: number) => String(levels[Math.round(v)] ?? '') } } : {};
  return {
    animation: false,
    grid: { left: 8, right: 16, top: 30, bottom: 30, containLabel: true },
    tooltip: { ...tooltip(t), formatter: (p: { data: { run: TuningRun } }) => runTip(p.data.run) },
    xAxis: { type: key === 'lr' ? 'log' : 'value', ...axis(t), splitLine: { show: false }, ...cat,
      ...(key === 'lr' ? { min: 0.0001, max: 0.1, axisLabel: { color: t.text, fontSize: 13, formatter: (v: number) => String(+v.toPrecision(1)) } } : {}),
      ...(key === 'dropout' ? { min: 0, max: 0.3 } : {}) },
    yAxis: { type: 'value', scale: true, ...axis(t), axisLine: { onZero: false, lineStyle: { color: t.axis } }, name: 'validation nMAE', nameLocation: 'end', nameGap: 12, nameTextStyle: { color: t.textMuted, fontSize: 13, align: 'left' } },
    series: [
      { type: 'scatter', symbolSize: 7, itemStyle: { color: t.axis, opacity: 0.55 }, data: other.map(pt) },
      { type: 'scatter', symbolSize: 10, itemStyle: { color: t.a }, z: 3, data: mine.map(pt) },
      { type: 'scatter', symbol: 'circle', symbolSize: 18, itemStyle: { color: 'transparent', borderColor: t.b, borderWidth: 2.5 }, z: 5, data: pick.map(pt) },
    ],
  };
}


/** one tuning run's session-1 validation nMAE per person, next to A0's configuration */
export function personValOption(people: string[], run: Record<string, number>, ref: Record<string, number> | null, names: [string, string], t: ChartTokens): EOption {
  const bar = (name: string, v: Record<string, number>, color: string) => ({ type: 'bar', name, barMaxWidth: 22, itemStyle: { color }, data: people.map((p) => v[p] ?? null) });
  return {
    animation: false,
    grid: { left: 8, right: 16, top: 40, bottom: 8, containLabel: true },
    legend: { top: 0, right: 0, textStyle: { color: t.text, fontSize: 13 }, data: ref ? names : [names[0]] },
    tooltip: { ...tooltip(t), trigger: 'axis', valueFormatter: (v: number) => (v === null ? '–' : v.toFixed(4)) },
    xAxis: { type: 'category', data: people, ...axis(t), splitLine: { show: false } },
    yAxis: { type: 'value', ...axis(t), name: 'validation nMAE', nameLocation: 'end', nameGap: 12, nameTextStyle: { color: t.textMuted, fontSize: 13, align: 'left' } },
    series: ref ? [bar(names[0], run, t.b), bar(names[1], ref, t.axis)] : [bar(names[0], run, t.b)],
  };
}
