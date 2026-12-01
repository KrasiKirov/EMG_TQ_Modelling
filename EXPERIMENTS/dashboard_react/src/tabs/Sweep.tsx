import { Accordion, Stack, Text } from '@mantine/core';
import { EChart } from '../components/EChart';
import { DataTable, SectionCard, type Column } from '../components/common';
import { Takeaway } from '../components/Takeaway';
import { lengthOption } from '../charts/windowSweep';
import { armLabel, armOf, CARRY, PEOPLE, pct, personMedian, RESET, SHARED_FROM, sweepHeadline, WS } from '../lib/windowSweep';
import { median } from '../lib/stats';
import { medianCI } from '../lib/boxstats';
import { secs } from '../lib/format';
import { useView } from '../state';
import { FINAL, pctChange } from '../lib/finalModel';

const FINAL_MEAN = pctChange(FINAL.all.mean);

/** the coverage of the interval for a median of the 6 people (lowest to highest person) */
const LEN_CI = `${Math.round(medianCI(PEOPLE.map((_, i) => i)).level * 1000) / 10} %`;
const f4 = (v: number) => (Number.isFinite(v) ? v.toFixed(4) : '–');

/** each sweep arm's median over people of its session-2 nMAE on the shared start, lowest first */
function ranked(): { arm: string; nmae: number }[] {
  return [...RESET, ...CARRY].map((arm) => ({ arm, nmae: median(PEOPLE.map((p) => personMedian(arm, p))) })).sort((a, b) => a.nmae - b.nmae);
}

/** what the long-window results measure: the windows ran at the learning rate tuned for 0.5 s, and some diverged */
function longWindowLine(f: NonNullable<typeof WS.followup>): string {
  const d = WS.diverged;
  return `Windows of 5 s and 10 s used the learning rate tuned for 0.5 s and diverged in ${d.w500.n} and ${d.w1000.n} of ${d.w1000.of} runs; `
    + `with the learning rate ÷ 3, ${f.person}'s 10 s error fell from ${f.median_nmae.w1000.toFixed(3)} to ${f.median_nmae.lr3.toFixed(3)} `
    + `(one person, ${f.seeds.length} seeds; ${f.diverged.lr3} of the ${f.seeds.length} runs still diverged). So the sweep shows that long windows are worse at that learning rate, not that they are worse in general.`;
}

/** the carried 2 s model against the 0.5 s window on the shared start, person by person: not a registered comparison */
function finalModelsLine(): string {
  const eff = PEOPLE.map((p) => Math.log(personMedian('carry200', p) / personMedian('w50', p)));
  const lower = eff.filter((e) => e < 0).length;
  return `The carried model (2 s window) and the 0.5 s window are about equal: the carried model's change against the 0.5 s window is ${pct(median(eff))} at the median of the `
    + `${PEOPLE.length} people, lower for ${lower} of them (not a registered comparison), scored from ${secs(SHARED_FROM)} s. The 0.5 s window, lowest here, and the carried model, the session-1 pick, are the two final models; the Final models tab tests them against each other on all 8 people, scored from 1 s (${FINAL_MEAN} on average).`;
}

/** which window length is best, in words */
function bestLines(): string[] {
  const best = ranked().slice(0, 3).map((x) => `${armLabel(x.arm)} (${x.nmae.toFixed(4)})`).join('; ');
  return [
    'Reset windows: 0.5 s had the lowest error of 0.5–10 s, at the learning rate tuned for 0.5 s. Carried state: no window length from 0.5 to 10 s differed clearly from 2 s.',
    finalModelsLine(),
    ...(WS.followup ? [longWindowLine(WS.followup)] : []),
    `Lowest median session-2 nMAE: ${best}. Scored from ${secs(SHARED_FROM)} s into each trial, where the 10 s window starts predicting, so these numbers differ from the sections above, which score each setting from 1 s (or its own first prediction).`,
    ...sweepHeadline(),
  ];
}

/** the window sweep (after the main study): which length is best, every history length on one chart with the selected
 * setting ringed, each setting's values; the per-person numbers collapsed */
export function SweepSection({ id }: { id: string }) {
  const { tokens } = useView();
  const arm = armOf(id);
  return (
    <SectionCard testId="study-sweep" title="The window sweep (session 2, exploratory)"
      description={`Run after the pick above and after the main study's session-2 results were seen; every length is also a setting in the filters below. The 0.5 s window's network with reset windows of 0.5–10 s, and the carried model's network trained in windows of 0.5–10 s: its memory always runs through the whole trial, the window sets how far back training reaches, and longer windows mean fewer weight updates per epoch. Neither network was re-tuned per length. 5 seeds (10–14) per person. ${arm ? `Ringed: ${armLabel(arm)}, the setting picked below.` : ''}`}>
      <Stack gap="lg">
        <Takeaway title="Which window length is best" lines={bestLines()} testId="window-headline" />
        <div>
          <Text size="md" fw={600} mb={4}>Session-2 nMAE by window length</Text>
          <Text size="sm" c="dimmed" mb={4}>
            Point: median of the 6 people; whiskers: its {LEN_CI} confidence interval (with 6 people, the range from the lowest to the highest person contains the true median {LEN_CI} of the time). All scored from {secs(SHARED_FROM)} s into each trial, where the 10 s window starts predicting.
            The whiskers show how much the people differ, not how much a setting changes each person's error: the comparisons above are made person by person, so compare settings in the per-person table below.
          </Text>
          <EChart label="Session-2 nMAE against window length, reset and carried state" height={380} option={lengthOption(tokens, arm)} />
        </div>
        <Settings arm={arm} />
        <Details />
      </Stack>
    </SectionCard>
  );
}

/** each setting on its own: the median of the 6 people, and its interval */
function Settings({ arm }: { arm: string | null }) {
  type R = { a: string; vals: number[] };
  const rows: R[] = RESET.concat(CARRY).map((a) => ({ a, vals: PEOPLE.map((p) => personMedian(a, p)) }));
  const cols: Column<R>[] = [
    { key: 'a', label: 'Setting', render: (r) => (r.a === arm ? <b>{armLabel(r.a)}</b> : armLabel(r.a)) },
    { key: 'm', label: 'Median nMAE (6 people)', align: 'right', render: (r) => f4(median(r.vals)), sort: (r) => median(r.vals) },
    { key: 'ci', label: `${LEN_CI} CI`, align: 'right', render: (r) => { const c = medianCI(r.vals); return `[${f4(c.lo)}, ${f4(c.hi)}]`; } },
    { key: 'd', label: 'Diverged runs', align: 'right', render: (r) => `${WS.diverged[r.a].n} of ${WS.diverged[r.a].of}` },
  ];
  return (
    <div data-testid="sweep-settings">
      <Text size="md" fw={600} mb={4}>Each setting</Text>
      <Text size="sm" c="dimmed" mb="sm">Session-2 nMAE from {secs(SHARED_FROM)} s into each trial; each person's value is the median over 5 seeds. A run diverged when its validation loss became NaN; as registered, it is kept and scored from the weights before the NaN.</Text>
      <DataTable columns={cols} rows={rows} rowKey={(r) => r.a} dense minWidth={620}
        rowClass={(r) => (r.a === arm ? 'selected-row' : undefined)} />
    </div>
  );
}

/** each person's median nMAE for every setting, collapsed */
function Details() {
  type P = { p: string } & Record<string, number | string>;
  const arms = RESET.concat(CARRY);
  const prow: P[] = [...PEOPLE.map((p) => ({ p, ...Object.fromEntries(arms.map((a) => [a, personMedian(a, p)])) })),
    { p: 'Median', ...Object.fromEntries(arms.map((a) => [a, median(PEOPLE.map((p) => personMedian(a, p)))])) }];
  const pcols: Column<P>[] = [
    { key: 'p', label: 'Person', render: (r) => (r.p === 'Median' ? <b>{r.p}</b> : r.p) },
    ...arms.map((a) => ({ key: a, label: armLabel(a).replace(/ window$/, ''), align: 'right' as const, render: (r: P) => f4(r[a] as number) })),
  ];
  return (
    <Accordion variant="contained">
      <Accordion.Item value="people">
        <Accordion.Control><Text fw={600} size="sm">Session-2 nMAE per person (MAE ÷ the 99th percentile of the person's measured active torque)</Text></Accordion.Control>
        <Accordion.Panel>
          <DataTable columns={pcols} rows={prow} rowKey={(r) => r.p} dense minWidth={1100} stickyFirst />
        </Accordion.Panel>
      </Accordion.Item>
    </Accordion>
  );
}
