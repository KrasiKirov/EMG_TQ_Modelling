// Chart of the tuning experiment (session-1 validation).
import type { EOption } from '../components/EChart';
import type { ChartTokens } from '../theme';

const axis = (t: ChartTokens) => ({
  axisLine: { lineStyle: { color: t.axis } }, axisTick: { lineStyle: { color: t.axis } },
  axisLabel: { color: t.text, fontSize: 13 }, splitLine: { lineStyle: { color: t.grid } },
  nameTextStyle: { color: t.textMuted, fontSize: 13 },
});
const tooltip = (t: ChartTokens) => ({ trigger: 'item', confine: true, backgroundColor: t.tooltipBg, borderColor: t.tooltipBorder, textStyle: { color: t.text, fontSize: 13 } });
/** one tuning run's session-1 validation nMAE per person, next to the 0.5 s window's configuration */
export function personValOption(people: string[], run: Record<string, number>, ref: Record<string, number> | null, names: [string, string], t: ChartTokens): EOption {
  const bar = (name: string, v: Record<string, number>, color: string) => ({ type: 'bar', name, barMaxWidth: 22, itemStyle: { color }, data: people.map((p) => v[p] ?? null) });
  return {
    animation: false,
    grid: { left: 8, right: 16, top: 40, bottom: 8, containLabel: true },
    // a legend only when two runs are compared
    legend: { show: !!ref, top: 0, right: 0, textStyle: { color: t.text, fontSize: 13 }, data: names },
    tooltip: { ...tooltip(t), trigger: 'axis', valueFormatter: (v: number) => (v === null ? '–' : v.toFixed(4)) },
    xAxis: { type: 'category', data: people, ...axis(t), splitLine: { show: false } },
    yAxis: { type: 'value', ...axis(t), name: 'validation nMAE', nameLocation: 'end', nameGap: 12, nameTextStyle: { color: t.textMuted, fontSize: 13, align: 'left' } },
    series: ref ? [bar(names[0], run, t.b), bar(names[1], ref, t.axis)] : [bar(names[0], run, t.b)],
  };
}
