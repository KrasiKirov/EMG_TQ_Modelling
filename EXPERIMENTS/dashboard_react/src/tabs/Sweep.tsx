import { useState } from 'react';
import { Accordion, Stack, Text } from '@mantine/core';
import { EChart } from '../components/EChart';
import { DataTable, Note, SectionCard, type Column } from '../components/common';
import { Takeaway } from '../components/Takeaway';
import { effectOption, lengthOption } from '../charts/windowSweep';
import { beyondSeedSpread, decisionLabel } from '../lib/decision';
import { armLabel, armOf, CARRY, decisionRows, familyTitle, pct, PEOPLE, personMedian, RESET, SHARED_FROM, sweepHeadline, WS, type DecisionRow } from '../lib/windowSweep';
import { median } from '../lib/stats';
import { secs } from '../lib/format';
import { useView } from '../state';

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
    + `(one person, ${f.seeds.length} seeds). So the sweep shows that long windows are worse at that learning rate, not that they are worse in general.`;
}

/** which window length is best, in words */
function bestLines(): string[] {
  const best = ranked().slice(0, 3).map((x) => `${armLabel(x.arm)} (${x.nmae.toFixed(4)})`).join('; ');
  return [
    'Best: 0.5–2 s of history. The 0.5 s reset window and the carried model (2 s window) are about equal; both are the final models.',
    ...(WS.followup ? [longWindowLine(WS.followup)] : []),
    `Lowest median session-2 nMAE: ${best}. Scored from ${secs(SHARED_FROM)} s into each trial, where the 10 s window starts predicting, so these numbers differ from the sections above, which score each setting from 1 s (or its own first prediction).`,
    ...sweepHeadline(),
  ];
}

/** the window sweep (after the main study): which length is best, every history length on one chart with the selected
 * setting ringed, its decisions; diverged runs, the learning-rate check and the reused runs collapsed */
export function SweepSection({ id }: { id: string }) {
  const { tokens } = useView();
  const arm = armOf(id);
  return (
    <SectionCard testId="study-sweep" title="History length: the window sweep (session 2, exploratory)"
      description={`Run after the main study's results were seen. Two fixed networks (the 0.5 s window's and the carried model's) trained with 0.5–10 s of history, seeds 10–14. ${arm ? `Ringed: ${armLabel(arm)}.` : ''}`}>
      <Stack gap="lg">
        <Takeaway title="Which window length is best" lines={bestLines()} testId="window-headline" />
        <div>
          <Text size="md" fw={600} mb={4}>Session-2 nMAE by history length</Text>
          <Text size="sm" c="dimmed" mb={4}>
            Line: median of the 6 people; dots: each person. All scored from {secs(SHARED_FROM)} s into each trial, where the 10 s window starts predicting.
          </Text>
          <EChart label="Session-2 nMAE against history length, reset and carried state" height={380} option={lengthOption(tokens, arm)} />
        </div>
        <Decisions key={arm ?? 'none'} arm={arm} />
        <Details />
      </Stack>
    </SectionCard>
  );
}

/** every registered comparison with its decision; the chosen one's per-person change */
function Decisions({ arm }: { arm: string | null }) {
  const { tokens } = useView();
  const rows = decisionRows();
  const mine = rows.find((r) => r.c.arm === arm) ?? rows.find((r) => r.c.decision === 'worse') ?? rows[0];
  const [pick, setPick] = useState(mine.key);
  const sel = rows.find((r) => r.key === pick) ?? mine;
  const cols: Column<DecisionRow>[] = [
    { key: 'what', label: 'Setting', render: (r) => r.what },
    { key: 'against', label: 'Against', render: (r) => r.against },
    { key: 'effect', label: 'Median change in nMAE', align: 'right', render: (r) => pct(r.c.effect) },
    { key: 'lower', label: 'People with lower error', align: 'right', render: (r) => `${r.lower} of ${PEOPLE.length}` },
    { key: 'from', label: 'Scored from (s)', align: 'right', render: (r) => secs(r.from) },
    { key: 'decision', label: 'Decision', render: (r) => (r.c.decision === 'no clear difference' ? decisionLabel(r.c) : <b>{decisionLabel(r.c)}</b>) },
    { key: 'beyond', label: 'Beyond seed spread', align: 'right', render: (r) => (r.c.seed_range ? `${beyondSeedSpread(r.c)} of ${Object.keys(r.c.seed_range).length}` : '–') },
  ];
  return (
    <div data-testid="sweep-decisions">
      <Text size="md" fw={600} mb={4}>Decisions</Text>
      <Text size="sm" c="dimmed" mb="sm">An effect counts only if all 6 people agree and the median is at least 5 %. Beyond seed spread: people whose every seed lies on the median's side of no change. Each pair is scored on the samples both predict. Click a row for each person's change.</Text>
      <Stack gap="md">
        {(['WS1', 'WS2', 'WS3'] as const).map((f) => (
          <div key={f}>
            <Text size="sm" fw={600} mb={4}>{familyTitle(f)}</Text>
            <DataTable columns={cols} rows={rows.filter((r) => r.family === f)} rowKey={(r) => r.key} dense minWidth={960}
              onRowClick={(r) => setPick(r.key)} rowClass={(r) => (r.key === pick ? 'selected-row' : undefined)}
              rowTestId={(r) => `decision-${r.key.replace(/ /g, '_')}`} />
          </div>
        ))}
        <div data-testid="sweep-effects">
          <Text size="sm" fw={600}>{sel.what} against {sel.against}: change in each person's median nMAE ({decisionLabel(sel.c)})</Text>
          <Text size="xs" c="dimmed" mb={4}>Above 0 (red): higher error than the comparison. Scored from {secs(sel.from)} s into each trial.</Text>
          <EChart label={`Per-person change in nMAE, ${sel.what} against ${sel.against}`} height={240} option={effectOption(sel.c.effects, tokens)} />
        </div>
      </Stack>
    </div>
  );
}

/** the per-person numbers, diverged runs, the 10 s learning-rate check and the protocol, collapsed */
function Details() {
  type P = { p: string } & Record<string, number | string>;
  const arms = RESET.concat(CARRY);
  const prow: P[] = [...PEOPLE.map((p) => ({ p, ...Object.fromEntries(arms.map((a) => [a, personMedian(a, p)])) })),
    { p: 'Median', ...Object.fromEntries(arms.map((a) => [a, median(PEOPLE.map((p) => personMedian(a, p)))])) }];
  const pcols: Column<P>[] = [
    { key: 'p', label: 'Person', render: (r) => (r.p === 'Median' ? <b>{r.p}</b> : r.p) },
    ...arms.map((a) => ({ key: a, label: armLabel(a).replace(/ window$/, ''), align: 'right' as const, render: (r: P) => f4(r[a] as number) })),
  ];
  type D = { a: string };
  const dcols: Column<D>[] = [
    { key: 'a', label: 'Setting', render: (r) => armLabel(r.a) },
    { key: 'n', label: 'Diverged runs', align: 'right', render: (r) => `${WS.diverged[r.a].n} of ${WS.diverged[r.a].of}` },
    { key: 'runs', label: 'Which (person, seed, epoch restored)', render: (r) => WS.diverged[r.a].runs.map(([p, s, e]) => `${p} ${s} (${e})`).join(', ') || '–' },
    { key: 'min', label: 'Training time, median (min)', align: 'right', render: (r) => WS.runtime[r.a].median_min.toFixed(0) },
  ];
  const f = WS.followup;
  type F = { s: number };
  const fcols: Column<F>[] = f ? [
    { key: 's', label: 'Seed', render: (r) => r.s },
    { key: 'w', label: 'Learning rate 0.00556 (sweep)', align: 'right', render: (r) => f4(f.nmae.w1000[r.s]) },
    { key: 'l', label: 'Learning rate 0.00185 (÷ 3)', align: 'right', render: (r) => f4(f.nmae.lr3[r.s]) },
  ] : [];
  return (
    <Accordion variant="contained" multiple>
      <Accordion.Item value="people">
        <Accordion.Control><Text fw={600} size="sm">The numbers per person (table)</Text></Accordion.Control>
        <Accordion.Panel>
          <DataTable columns={pcols} rows={prow} rowKey={(r) => r.p} dense minWidth={1100} stickyFirst />
        </Accordion.Panel>
      </Accordion.Item>
      <Accordion.Item value="diverged">
        <Accordion.Control><Text fw={600} size="sm">Diverged runs and training time</Text></Accordion.Control>
        <Accordion.Panel>
          <Text size="sm" mb="sm">A run diverged when its validation loss became NaN during training. As registered before any session-2 score, these runs are kept and scored from the weights Keras restored: the best epoch before the NaN (the epoch shown).</Text>
          <DataTable columns={dcols} rows={arms.map((a) => ({ a }))} rowKey={(r) => r.a} dense minWidth={820} />
        </Accordion.Panel>
      </Accordion.Item>
      {f && (
        <Accordion.Item value="lr3" data-testid="sweep-followup">
          <Accordion.Control><Text fw={600} size="sm">10 s window with the learning rate ÷ 3 ({f.person}, {f.seeds.length} seeds)</Text></Accordion.Control>
          <Accordion.Panel>
            <Stack gap="sm">
              <Text size="sm">
                Registered after the divergences and before any session-2 score: does the 10 s penalty come from unstable training? Descriptive only.
                Diverged: <b>{f.diverged.w1000} of {f.seeds.length}</b> runs at the sweep's learning rate, <b>{f.diverged.lr3} of {f.seeds.length}</b> at ÷ 3.
                Median session-2 nMAE: {f4(f.median_nmae.w1000)} → <b>{f4(f.median_nmae.lr3)}</b>, against {f4(median(Object.values(WS.descriptive.w50[f.person])))} for {f.person}'s
                0.5 s window on the same start ({secs(f.score_from_s)} s).
              </Text>
              <DataTable columns={fcols} rows={f.seeds.map((s) => ({ s }))} rowKey={(r) => String(r.s)} dense minWidth={520} />
              <Note>For {f.person}, most of the 10 s window's extra error went away with a lower learning rate, so the 10 s result mostly reflects the training settings, not the window length. Not tested for the other 5 people.</Note>
            </Stack>
          </Accordion.Panel>
        </Accordion.Item>
      )}
      <Accordion.Item value="about">
        <Accordion.Control><Text fw={600} size="sm">Reused runs</Text></Accordion.Control>
        <Accordion.Panel>
          <Text size="sm">The 0.5 s window reuses the main study's runs for seeds 10–12; carried with a 2 s window is the chosen carried model.</Text>
        </Accordion.Panel>
      </Accordion.Item>
    </Accordion>
  );
}
