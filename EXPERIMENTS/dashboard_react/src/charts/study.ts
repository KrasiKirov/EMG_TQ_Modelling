// ECharts options for the results page.
import type { EOption } from '../components/EChart';
import type { ChartTokens } from '../theme';
import { posLabel, seedsN } from '../lib/format';
import { seedSeries, seedTooltip, type SeedSide } from './seedbox';
import { boxStats } from '../lib/boxstats';


/** text under a box: the median in bold, then its interval in grey on the same line ("" without runs) */
function ciLabels(cells: { v: number }[][], d: number): string[] {
  const f = (v: number) => v.toFixed(Math.abs(v) >= 10 ? Math.min(d, 1) : d);
  return cells.map((c) => {
    const s = boxStats(c.map((p) => p.v));
    if (!s.n) return '';
    return `{m|${f(s.median)}}` + (s.n > 1 ? ` {ci|[${f(s.ci.lo)}, ${f(s.ci.hi)}]}` : '');
  });
}
const ciRich = (t: ChartTokens) => ({
  m: { fontSize: 13, fontWeight: 600, color: t.text, lineHeight: 18 },
  ci: { fontSize: 13, color: t.textMuted, lineHeight: 16 },
});

/** lowest R² drawn on a per-position axis; runs below it are marked with an arrow at the floor */
const R2_FLOOR = -1;

const axisCommon = (t: ChartTokens) => ({
  axisLine: { lineStyle: { color: t.axis } }, axisTick: { lineStyle: { color: t.axis } },
  axisLabel: { color: t.text, fontSize: 13 }, splitLine: { lineStyle: { color: t.grid } },
});

/** one box per person: training time of every seed (minutes), with the median's CI beside it */
export function runtimeOption(people: { subj: string; seeds: number[]; seconds: number[] }[], t: ChartTokens): EOption {
  const side: SeedSide = { name: 'Seeds', color: t.a, offset: 0,
    cells: people.map((p) => p.seconds.map((s, i) => ({ seed: p.seeds[i], v: s / 60 })).filter((x) => Number.isFinite(x.v))) };
  const kOf = (p: { seriesType?: string; dataIndex: number; value?: unknown }) => (p.seriesType === 'boxplot' ? p.dataIndex : Array.isArray(p.value) ? Number(p.value[3]) : -1);
  const labels = ciLabels(side.cells, 1);
  return {
    animation: false,
    grid: { left: 8, right: 12, top: 30, bottom: 30, containLabel: true },
    tooltip: {
      trigger: 'item', confine: true, backgroundColor: t.tooltipBg, borderColor: t.tooltipBorder, textStyle: { color: t.text, fontSize: 13 },
      formatter: (p: { seriesType?: string; dataIndex: number; value?: unknown }) => {
        const k = kOf(p);
        return k >= 0 ? `<b>${people[k].subj}</b>` + seedTooltip(side, k, 1, ' min') : '';
      },
    },
    xAxis: [
      { type: 'category', data: people.map((p) => p.subj), ...axisCommon(t),
        axisLabel: { color: t.text, fontSize: 13, lineHeight: 18, rich: ciRich(t), formatter: (v: string, k: number) => `${v}\n${labels[k] ?? ''}` },
        name: 'median [interval]', nameLocation: 'middle', nameGap: 44, nameTextStyle: { color: t.textMuted, fontSize: 13 } },
      { type: 'value', min: -0.5, max: people.length - 0.5, show: false },
    ],
    yAxis: { type: 'value', min: 0, ...axisCommon(t), axisLine: { onZero: false, lineStyle: { color: t.axis } }, name: 'minutes per run', nameTextStyle: { color: t.textMuted, fontSize: 13, align: 'left' },
             axisLabel: { color: t.text, fontSize: 13 } },
    series: seedSeries(side, t, { mode: 'box', boxWidth: [10, 40] }),
  };
}

// ── every person on one chart: median over seeds at each position ───────────
/** one colour per person, fixed by the person's place in the study (never by rank); passes the colour-blind check; each person also has its own symbol */
const PERSON_COLOURS = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300'];
const PERSON_SYMBOLS = ['circle', 'rect', 'triangle', 'diamond', 'emptyCircle', 'emptyRect'];

export interface PersonLine { subj: string; positions: number[]; values: number[][]; mae?: number[][] }

/** median over seeds per position, one line per person, x = the actual ankle angle (rad); R² below R2_FLOOR is drawn at the floor */
export function allPeopleOption(people: PersonLine[], order: string[], m: 'r2' | 'nmae', t: ChartTokens, overText?: string): EOption {
  const r2 = m === 'r2';
  const stats = (vs: number[]) => boxStats(vs.filter(Number.isFinite));
  const xs = people.flatMap((p) => p.positions);
  const xlo = Math.floor((Math.min(...xs) - 0.05) * 10) / 10, xhi = Math.ceil((Math.max(...xs) + 0.05) * 10) / 10;
  const meds = people.flatMap((p) => p.values.map((v) => stats(v).median)).filter(Number.isFinite);
  const ylo = r2 ? Math.max(R2_FLOOR, Math.floor(Math.min(...meds) * 4) / 4) : 0;
  const d = r2 ? 2 : 3;
  const over = overText ?? `median over ${seedsN(people.flatMap((p) => p.values.map((v) => v.length)))}`;
  // a gridline every 0.05 on a 0.25-tall axis, every 0.1 up to 0.5 tall, else every 0.25
  const step = 1 - ylo <= 0.25 ? 0.05 : 1 - ylo <= 0.5 ? 0.1 : 0.25;
  const series = people.map((p) => {
    const k = Math.max(0, order.indexOf(p.subj));
    const colour = PERSON_COLOURS[k % PERSON_COLOURS.length];
    return {
      type: 'line', name: p.subj, symbol: PERSON_SYMBOLS[k % PERSON_SYMBOLS.length], symbolSize: 10,
      lineStyle: { width: 2, color: colour }, itemStyle: { color: colour },
      emphasis: { focus: 'series' }, connectNulls: true,
      data: p.positions.map((x, j) => {
        const s = stats(p.values[j]);
        if (!s.n) return { value: [x, null] };
        const floored = r2 && s.median < R2_FLOOR;
        const ci = s.n > 1 ? ` [${s.ci.lo.toFixed(d)}, ${s.ci.hi.toFixed(d)}]` : '';
        const mae = p.mae ? stats(p.mae[j]) : null;
        return {
          value: [x, floored ? R2_FLOOR : s.median],
          tip: `<b>${p.subj}</b> · position ${j + 1} (${posLabel(x)} rad)<br/>${r2 ? 'R²' : 'nMAE'} ${s.median.toFixed(d)}${ci}`
            + (floored ? ` (below ${R2_FLOOR}, drawn at ${R2_FLOOR})` : '')
            + (mae && mae.n ? `<br/>MAE ${mae.median.toFixed(2)} Nm` : '') + `<br/>${s.n} seed${s.n === 1 ? '' : 's'}`,
        };
      }),
    };
  });
  return {
    animation: false,
    grid: { left: 8, right: 20, top: 64, bottom: 34, containLabel: true },
    legend: { top: 0, right: 0, itemWidth: 22, selectedMode: false, textStyle: { color: t.text, fontSize: 13 } },
    tooltip: { trigger: 'item', confine: true, backgroundColor: t.tooltipBg, borderColor: t.tooltipBorder, textStyle: { color: t.text, fontSize: 13 },
               formatter: (p: { data: { tip?: string } }) => p.data.tip ?? '' },
    xAxis: { type: 'value', min: xlo, max: xhi, ...axisCommon(t), splitLine: { show: false },
             name: 'ankle position (rad)', nameLocation: 'middle', nameGap: 28, nameTextStyle: { color: t.textMuted, fontSize: 13 } },
    yAxis: { type: 'value', min: ylo, ...(r2 ? { max: 1, interval: step } : {}), ...axisCommon(t), axisLine: { onZero: false, lineStyle: { color: t.axis } },
             name: `${r2 ? 'R²' : 'nMAE'} (${over})`, nameTextStyle: { color: t.textMuted, fontSize: 13, align: 'left' } },
    series,
  };
}
