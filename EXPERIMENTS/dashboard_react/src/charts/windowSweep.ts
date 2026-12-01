// ECharts options for the window sweep section of the results page.
import type { EOption } from '../components/EChart';
import type { ChartTokens } from '../theme';
import { median } from '../lib/stats';
import { medianCI } from '../lib/boxstats';
import { CARRY, PEOPLE, personMedian, RESET, WS } from '../lib/windowSweep';

const axis = (t: ChartTokens) => ({
  axisLine: { lineStyle: { color: t.axis } }, axisTick: { lineStyle: { color: t.axis } },
  axisLabel: { color: t.text, fontSize: 13 }, splitLine: { lineStyle: { color: t.grid } },
  nameTextStyle: { color: t.textMuted, fontSize: 13 },
});

/** session-2 nMAE against window length (0.5, 1, 2, 5, 10 s evenly spaced): per memory, the median of the 6 people as a
 * point with its order-statistic confidence interval as whiskers; ringed: the selected setting's arm (none when it is not in the sweep) */
export function lengthOption(t: ChartTokens, current: string | null): EOption {
  const fam = [{ name: 'reset at every window', arms: RESET, color: t.a, dx: -0.07 }, { name: 'carried through the trial', arms: CARRY, color: t.b, dx: 0.07 }];
  const LEN = RESET.map((a) => WS.lengths_s[a]);
  const people = (a: string) => PEOPLE.map((p) => personMedian(a, p));
  const pct = (l: number) => `${Math.round(l * 1000) / 10} %`;
  const series: unknown[] = fam.flatMap((f) => [
    { type: 'line', name: f.name, color: f.color, symbol: 'circle', symbolSize: 12, lineStyle: { width: 1.5, opacity: 0.6 }, z: 4,
      itemStyle: { color: f.color, borderColor: t.surface, borderWidth: 1.5 },
      data: f.arms.map((a, i) => ({ value: [i + f.dx, median(people(a))], arm: a })) },
    { type: 'custom', name: f.name, z: 3, silent: true, encode: { x: 0, y: [1, 2] },
      data: f.arms.map((a, i) => { const c = medianCI(people(a)); return [i + f.dx, c.lo, c.hi]; }),
      renderItem: (_: unknown, api: { value: (i: number) => number; coord: (p: number[]) => number[] }) => {
        const x = api.value(0), lo = api.coord([x, api.value(1)]), hi = api.coord([x, api.value(2)]), w = 6;
        const style = { stroke: f.color, lineWidth: 2 };
        return { type: 'group', children: [
          { type: 'line', shape: { x1: lo[0], y1: lo[1], x2: hi[0], y2: hi[1] }, style },
          { type: 'line', shape: { x1: lo[0] - w, y1: lo[1], x2: lo[0] + w, y2: lo[1] }, style },
          { type: 'line', shape: { x1: hi[0] - w, y1: hi[1], x2: hi[0] + w, y2: hi[1] }, style },
        ] };
      } },
  ]);
  const fc = fam.find((f) => current && f.arms.includes(current));
  if (fc && current) {
    const i = fc.arms.indexOf(current);
    series.push({ type: 'scatter', name: 'selected setting', color: t.ink, symbolSize: 22, z: 5, silent: true,
      itemStyle: { color: 'transparent', borderColor: t.ink, borderWidth: 2 },
      data: [[i + fc.dx, median(people(current))]] });
  }
  return {
    animation: false,
    grid: { left: 8, right: 16, top: 40, bottom: 36, containLabel: true },
    legend: { top: 0, left: 0, data: [...fam.map((f) => f.name), ...(fc ? ['selected setting'] : [])], textStyle: { color: t.text, fontSize: 13 } },
    tooltip: {
      trigger: 'item', backgroundColor: t.tooltipBg, borderColor: t.tooltipBorder, textStyle: { color: t.text, fontSize: 13 },
      formatter: (p: { seriesName: string; data: { arm?: string } }) => {
        const a = p.data.arm;
        if (!a) return '';
        const c = medianCI(people(a));
        return `${p.seriesName}, ${WS.lengths_s[a]} s<br/>median of the 6 people: nMAE ${median(people(a)).toFixed(4)}`
          + `<br/>${pct(c.level)} CI ${c.lo.toFixed(4)} to ${c.hi.toFixed(4)}`;
      },
    },
    xAxis: { type: 'value', min: -0.4, max: LEN.length - 0.6, name: 'window length (s)', nameLocation: 'middle', nameGap: 30, ...axis(t),
             axisTick: { lineStyle: { color: t.axis }, customValues: LEN.map((_, i) => i) },
             axisLabel: { color: t.text, fontSize: 13, customValues: LEN.map((_, i) => i), formatter: (v: number) => `${LEN[v]}` },
             splitLine: { show: false } },
    yAxis: { type: 'value', min: 0, ...axis(t), axisLine: { show: false } },
    series: series as EOption['series'],
  };
}
