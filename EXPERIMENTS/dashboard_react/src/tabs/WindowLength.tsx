import { Stack, Text, Title } from '@mantine/core';
import { secs } from '../lib/format';
import { Takeaway } from '../components/Takeaway';
import { armLabel, CARRY, PEOPLE, personMedian, RESET, SHARED_FROM, sweepHeadline, WS } from '../lib/windowSweep';
import { median } from '../lib/stats';
import { SweepSection } from './Sweep';

/** each sweep arm's median over people of its session-2 nMAE on the shared start, lowest first */
function ranked(): { arm: string; nmae: number }[] {
  return [...RESET, ...CARRY].map((arm) => ({ arm, nmae: median(PEOPLE.map((p) => personMedian(arm, p))) })).sort((a, b) => a.nmae - b.nmae);
}

/** what the long-window results measure: the windows ran at the learning rate tuned for 0.5 s, and some diverged */
function longWindowLine(f: NonNullable<typeof WS.followup>): string {
  const d = WS.diverged;
  return `Windows of 5 s and 10 s used the learning rate tuned for 0.5 s and diverged in ${d.w500.n} and ${d.w1000.n} of ${d.w1000.of} runs; `
    + `with the learning rate ÷ 3, ${f.person}'s 10 s error fell from ${f.median_nmae.w1000.toFixed(3)} to ${f.median_nmae.lr3.toFixed(3)} `
    + `(one person, ${f.seeds.length} seeds). So the sweep shows that long windows are worse at that learning rate, not that they are worse in general.`;
}

/** how much history the model gets, how that changes the error, and which length is best */
export function WindowLengthTab() {
  const r = ranked();
  const best = r.slice(0, 3).map((x) => `${armLabel(x.arm)} (${x.nmae.toFixed(4)})`).join('; ');
  const lines = [
    'Best: 0.5–2 s of history. The 0.5 s reset window and A0 (carried, 2 s chunks) are about equal; both are the final models.',
    ...(WS.followup ? [longWindowLine(WS.followup)] : []),
    `Lowest median session-2 nMAE: ${best}. Scored from ${secs(SHARED_FROM)} s into each trial, where the 10 s window starts predicting, so these numbers differ from the Runs tab, which scores each setting from 1 s (or its own first prediction).`,
    ...sweepHeadline(),
  ];
  return (
    <Stack gap="lg" data-testid="window-page">
      <div className="page-heading">
        <Title order={2}>Window length</Title>
        <Text size="sm" c="dimmed">
          The model predicts torque from the recent EMG. With a <b>reset window</b> it sees only the last 0.2–10 s and starts from a blank memory at every
          window. With <b>carried state</b> its memory runs through the whole trial; it is trained in chunks of 0.5–10 s. The window sweep trained both kinds
          at every length (seeds 10–14, the same 6 people) and tested them on session 2.
        </Text>
      </div>
      <Takeaway title="Which is best" lines={lines} testId="window-headline" />
      <SweepSection id="" />
    </Stack>
  );
}
