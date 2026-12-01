import { Accordion, Stack, Text } from '@mantine/core';
import { EChart } from '../components/EChart';
import { DataTable, SectionCard, type Column } from '../components/common';
import { lengthOption } from '../charts/windowSweep';
import { armLabel, CARRY, PEOPLE, personMedian, RESET, SHARED_FROM } from '../lib/windowSweep';
import { median } from '../lib/stats';
import { medianCI } from '../lib/boxstats';
import { secs } from '../lib/format';
import { useView } from '../state';

/** the coverage of the interval for a median of the 6 people (lowest to highest person) */
const LEN_CI = `${Math.round(medianCI(PEOPLE.map((_, i) => i)).level * 1000) / 10} %`;
const f4 = (v: number) => (Number.isFinite(v) ? v.toFixed(4) : '–');

/** the window sweep (after the main study): every history length on one chart; the
 * per-person numbers collapsed */
export function SweepSection() {
  const { tokens } = useView();
  return (
    <SectionCard testId="study-sweep" title="The window sweep (session 2)"
      description={`Reset windows from 0.2 to 10 s and carried windows from 0.5 to 10 s, tested on session 2. Reset windows use the 0.5 s reset window's hyperparameters, carried windows the carried 2 s model's. 5 seeds (10–14) per subject.`}>
      <Stack gap="lg">
        <div>
          <Text size="md" fw={600} mb={4}>Session-2 nMAE by window length</Text>
          <Text size="sm" c="dimmed" mb={4}>
            Point: median of the 6 subjects. Whiskers: lowest to highest subject ({LEN_CI} confidence interval for the median).
            Scored from {secs(SHARED_FROM)} s into each trial, where the 10 s window starts predicting.
            The whiskers show how far apart the subjects are, not how much the window length changes one subject's
            error: for that, compare a subject's row across lengths in <i>Session-2 nMAE per subject</i> below.
          </Text>
          <EChart label="Session-2 nMAE against window length, reset and carried state" height={380} option={lengthOption(tokens)} />
        </div>
        <Details />
      </Stack>
    </SectionCard>
  );
}

/** each person's median nMAE for every setting, collapsed */
function Details() {
  type P = { p: string } & Record<string, number | string>;
  const arms = RESET.concat(CARRY);
  const prow: P[] = [...PEOPLE.map((p) => ({ p, ...Object.fromEntries(arms.map((a) => [a, personMedian(a, p)])) })),
    { p: 'Median', ...Object.fromEntries(arms.map((a) => [a, median(PEOPLE.map((p) => personMedian(a, p)))])) }];
  const pcols: Column<P>[] = [
    { key: 'p', label: 'Subject', render: (r) => (r.p === 'Median' ? <b>{r.p}</b> : r.p) },
    ...arms.map((a) => ({ key: a, label: armLabel(a).replace(/ window$/, ''), align: 'right' as const, render: (r: P) => f4(r[a] as number) })),
  ];
  return (
    <Accordion variant="contained">
      <Accordion.Item value="people">
        <Accordion.Control><Text fw={600} size="sm">Session-2 nMAE per subject</Text></Accordion.Control>
        <Accordion.Panel>
          <DataTable columns={pcols} rows={prow} rowKey={(r) => r.p} dense minWidth={1100} stickyFirst />
        </Accordion.Panel>
      </Accordion.Item>
    </Accordion>
  );
}
