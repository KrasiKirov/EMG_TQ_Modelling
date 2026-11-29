// ECharts options for the window sweep section of the results page.
import type { EOption } from '../components/EChart';
import type { ChartTokens } from '../theme';
import { alpha } from '../theme';
import { median } from '../lib/stats';
import { CARRY, PEOPLE, personMedian, RESET, WS } from '../lib/windowSweep';

const axis = (t: ChartTokens) => ({
  axisLine: { lineStyle: { color: t.axis } }, axisTick: { lineStyle: { color: t.axis } },
  axisLabel: { color: t.text, fontSize: 13 }, splitLine: { lineStyle: { color: t.grid } },
  nameTextStyle: { color: t.textMuted, fontSize: 13 },
});

/** session-2 nMAE against history length (0.5, 1, 2, 5, 10 s evenly spaced): the median of the 6 people as a line, each
 * person as a dot; ringed: the selected setting's arm (none when it is not in the sweep) */
export function lengthOption(t: ChartTokens, current: string | null): EOption {
  const fam = [{ name: 'reset at every window', arms: RESET, color: t.a, dx: -0.07 }, { name: 'carried through the trial', arms: CARRY, color: t.b, dx: 0.07 }];
  const LEN = RESET.map((a) => WS.lengths_s[a]);
  const series = fam.flatMap((f) => [
    { type: 'line', name: f.name, color: f.color, symbolSize: 8, lineStyle: { width: 2.2 }, z: 3,
      data: f.arms.map((a, i) => [i, median(PEOPLE.map((p) => personMedian(a, p)))]) },
    { type: 'scatter', name: f.name, color: alpha(f.color, 0.45), symbolSize: 6, z: 2,
      data: f.arms.flatMap((a, i) => PEOPLE.map((p) => ({ value: [i + f.dx, personMedian(a, p)], person: p, arm: a }))) },
  ]);
  const fc = fam.find((f) => current && f.arms.includes(current));
  if (fc && current) {
    const i = fc.arms.indexOf(current);
    series.push({ type: 'scatter', name: 'selected setting', color: t.ink, symbolSize: 20, z: 5, silent: true,
      itemStyle: { color: 'transparent', borderColor: t.ink, borderWidth: 2 },
      data: [[i, median(PEOPLE.map((p) => personMedian(current, p)))]] } as never);
  }
  return {
    animation: false,
    grid: { left: 8, right: 16, top: 40, bottom: 36, containLabel: true },
    legend: { top: 0, left: 0, data: [...fam.map((f) => f.name), ...(fc ? ['selected setting'] : [])], textStyle: { color: t.text, fontSize: 13 } },
    tooltip: {
      trigger: 'item', backgroundColor: t.tooltipBg, borderColor: t.tooltipBorder, textStyle: { color: t.text, fontSize: 13 },
      formatter: (p: { seriesType: string; seriesName: string; value: number[]; data: { person?: string; arm?: string } }) => (p.seriesType === 'scatter' && p.data.person
        ? `${p.data.person} · ${p.seriesName}, ${WS.lengths_s[p.data.arm!]} s<br/>nMAE ${p.value[1].toFixed(4)} (median of 5 seeds)`
        : `${p.seriesName}, ${LEN[p.value[0]]} s<br/>median of the 6 people: nMAE ${p.value[1].toFixed(4)}`),
    },
    xAxis: { type: 'value', min: -0.4, max: LEN.length - 0.6, name: 'history length (s)', nameLocation: 'middle', nameGap: 30, ...axis(t),
             axisTick: { lineStyle: { color: t.axis }, customValues: LEN.map((_, i) => i) },
             axisLabel: { color: t.text, fontSize: 13, customValues: LEN.map((_, i) => i), formatter: (v: number) => `${LEN[v]}` },
             splitLine: { show: false } },
    yAxis: { type: 'value', min: 0, ...axis(t), axisLine: { show: false } },
    series,
  };
}

/** one bar per person: the effect of a comparison (percent change of the median nMAE over seeds); dashed: the median of the people */
export function effectOption(effects: Record<string, number>, t: ChartTokens): EOption {
  const v = PEOPLE.map((p) => Math.round(Math.expm1(effects[p]) * 1000) / 10);
  return {
    animation: false,
    grid: { left: 8, right: 12, top: 14, bottom: 8, containLabel: true },
    tooltip: { trigger: 'axis', backgroundColor: t.tooltipBg, borderColor: t.tooltipBorder, textStyle: { color: t.text, fontSize: 13 },
               valueFormatter: (x: number) => `${x > 0 ? '+' : ''}${x.toFixed(1)} %` },
    xAxis: { type: 'category', data: PEOPLE, ...axis(t) },
    yAxis: { type: 'value', ...axis(t), axisLabel: { color: t.text, fontSize: 12, formatter: '{value} %' } },
    series: [{
      type: 'bar', barWidth: '55%', data: v.map((x) => ({ value: x, itemStyle: { color: x > 0 ? t.bad : t.good } })),
      markLine: { silent: true, symbol: 'none', lineStyle: { color: t.textMuted, type: 'dashed' },
                  label: { formatter: 'median', position: 'insideEndTop', color: t.textMuted, fontSize: 12 }, data: [{ yAxis: median(v) }] },
    }],
  };
}
