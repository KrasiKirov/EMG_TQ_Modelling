import { useEffect, useMemo, useState, type ReactNode } from 'react';
import { Group, Select, SimpleGrid, Stack, Text, Title } from '@mantine/core';
import { EChart } from '../components/EChart';
import { DataTable, Note, SectionCard, type Column } from '../components/common';
import { Takeaway } from '../components/Takeaway';
import { factorOption, personValOption } from '../charts/tuning';
import { CONFIRM, type TuningRun } from '../lib/results';
import { median } from '../lib/stats';
import {
  bestPerValue, CELL_NAME, cellRuns, cellWinners, DEFAULT_RUN, FILTERS, isCellWinner, 
  pickRun, rankOf, runById, runOptions, RUNS, settingOf, sourceRun, topRuns, topSummary, valueOf, type FilterKey,
} from '../lib/tuning';
import { fmt } from '../lib/format';
import { useView } from '../state';
import { configName } from '../lib/labels';

const f4 = (v: number | null | undefined) => (v === null || v === undefined || !Number.isFinite(v) ? '–' : v.toFixed(4));
const lr = (v: number | null | undefined) => (v === null || v === undefined ? '–' : String(+v.toPrecision(3)));
const size = (r: TuningRun) => `${r.units} × ${r.layers}`;
const histName = (r: TuningRun) => CELL_NAME[r.cell] ?? r.cell;
const runName = (r: TuningRun) => configName(r.config);

/** the run in the address bar (#page=tuning&run=<id>); anything else opens A0's configuration */
function runFromHash(): TuningRun {
  const id = new URLSearchParams(window.location.hash.replace(/^#/, '')).get('run');
  return (id && runById(id)) || runById(DEFAULT_RUN)!;
}

/** Same template as the results page: the filters choose one tuning run; every section below shows that run.
 * The last two sections are the two final models, whatever is chosen. */
/** A0's network, read from the page data: units, layers, dropout and learning rate */
const A0 = settingOf('FE_A0');

export function HyperparameterTab() {
  const [run, setRun] = useState<TuningRun>(runFromHash);
  const [moved, setMoved] = useState<string[]>([]);
  useEffect(() => {
    const h = `#page=tuning&run=${encodeURIComponent(run.id)}`;
    if (window.location.hash !== h) window.history.replaceState(null, '', h);
  }, [run]);
  const choose = (key: FilterKey, value: string) => {
    const next = pickRun(run, key, value);
    setMoved(FILTERS.filter((f) => f.key !== key && valueOf(run, f.key) !== valueOf(next, f.key))
      .map((f) => `${f.label}: ${valueOf(run, f.key)} → ${valueOf(next, f.key)}`));
    setRun(next);
  };
  const select = (r: TuningRun) => { setMoved([]); setRun(r); };
  const rank = rankOf(run);
  return (
    <Stack gap="lg" data-testid="final-page">
      <div className="page-heading">
        <Title order={2}>Hyperparameter tuning</Title>
        <Text size="sm" c="dimmed">
          How {A0.units} units, {A0.layers} layer{A0.layers === 1 ? '' : 's'}, the learning rate and the dropout were chosen: {RUNS.length} tuning runs, each scored on session-1 validation only.
          The filters pick a run; the page opens on A0's.
        </Text>
      </div>
      <Takeaway title={`Why A0 is ${A0.units} × ${A0.layers}, dropout ${A0.dropout}, learning rate ${A0.lr}`} lines={whyLines()} testId="final-headline" />
      <Process />
      <div className="filters" data-testid="final-filters">
        <Group gap="md" wrap="wrap" align="end">
          {FILTERS.map((x) => (
            <Select key={x.key} label={x.label} aria-label={x.label} w={x.key === 'cell' ? 190 : x.key === 'batch' ? 160 : 130} value={valueOf(run, x.key)} allowDeselect={false}
              data={runOptions(run, x.key)} onChange={(v) => v && choose(x.key, v)} />
          ))}
        </Group>
        <Text size="sm" mt={6} data-testid="run-name">
          Showing: <b>{histName(run)}, {runName(run)}</b> · {size(run)} · validation nMAE {f4(run.score)} ·
          {' '}rank {rank.all} of {rank.of} overall, {rank.inCell} of {rank.ofCell} in its history
        </Text>
      </div>
      <Stack gap={4} mt={-8}>
        {moved.length > 0 && (
          <Text size="sm" data-testid="run-moved">Moved to the nearest run that exists: {moved.join('; ')}.</Text>
        )}
        {runNotes(run).map((n) => <Note key={n}>{n}</Note>)}
      </Stack>
      <PerPerson run={run} />
      <Search run={run} onPick={select} />
      <CellSearch run={run} onPick={select} />
      <Winners run={run} />
      <ValidationVsTest />
      <Values />
    </Stack>
  );
}

/** step by step: how a configuration was drawn, refined and chosen, with A0's own numbers as the example */
function Process() {
  const runs = cellRuns('carry_2s');
  const by = (c: string) => runs.find((r) => r.config === c);
  const d5 = by('d5')!, f3 = by('f3');
  const fine = runs.filter((r) => r.round === 'fine');
  const lrLo = Math.max(0.0003, d5.lr / 3), lrHi = Math.min(0.03, d5.lr * 3);
  const dLo = Math.max(0, d5.dropout - 0.1), dHi = Math.min(0.3, d5.dropout + 0.1);
  const steps: [string, ReactNode][] = [
    ['Score', <>Train on the first 80 % of each session-1 trial, predict the last 20 % (after a gap). Score = mean over people of log nMAE; lower is better.</>],
    ['1. Coarse', <>6 random configurations, the same in every history: units 8–64, layers 1–2, <b>dropout uniform 0–0.3</b>, <b>learning rate log-uniform 0.0003–0.03</b>, batch 32–128. Plus last semester's 8 × 2.</>],
    ['2. Fine', <>4 configurations around the history's best coarse one: learning rate ×/÷ 3, dropout ± 0.1, units ± one step.</>],
    ['3. Seed check', <>The best 2 get a second seed. Winner: the smallest network within one standard error of the best; if equal size, the lower score.</>],
    ['4. A0', <>The history winner with the lowest score on the time points every history predicts (pre-registered rule).</>],
  ];
  return (
    <SectionCard testId="final-process" title="How the tuning worked"
      description="Configurations are drawn whole; nothing was tuned one value at a time.">
      <Stack gap="md">
        <Stack gap={4}>
          {steps.map(([t, body]) => <Text key={t} size="sm"><b>{t}:</b> {body}</Text>)}
        </Stack>
        <div className="takeaway">
          <Text size="sm" fw={700} mb={4}>Where A0's dropout {fmt(d5.dropout, 3)} and learning rate {lr(d5.lr)} came from</Text>
          <Stack gap={4}>
            <Text size="sm">Coarse: random draw 6 scored {f4(d5.score)}, best of 7.</Text>
            <Text size="sm">Fine: 4 runs with learning rate {lr(lrLo)}–{lr(lrHi)} and dropout {fmt(dLo, 3)}–{fmt(dHi, 3)} scored {fine.map((r) => f4(r.score)).join(', ')}. None beat it.</Text>
            <Text size="sm">Seed check: random draw 6 against {f3 ? 'fine run 4' : 'the runner-up'}, both 64 × 1, so the lower score won: random draw 6.</Text>
            <Text size="sm">The 0.5 s window: there fine run 4 (dropout 0.004, learning rate 0.00556) beat random draw 6.</Text>
          </Stack>
        </div>
      </Stack>
    </SectionCard>
  );
}

/** the headline: what the whole search says about each value */
function whyLines(): string[] {
  const u = bestPerValue('units'), l = bestPerValue('layers'), ts = topSummary(10);
  const list = (xs: { value: number; best: number }[]) => xs.map((x) => `${x.value}: ${f4(x.best)}`).join(', ');
  return [
    `Units: best score per size ${list(u)}. 64 is best and the largest allowed (the cap set on 25 Nov), so the best size may lie above the range searched.`,
    `Layers: best 1-layer ${f4(l.find((x) => x.value === 1)?.best)}, best 2-layer ${f4(l.find((x) => x.value === 2)?.best)}.`,
    `Dropout and learning rate: the values of the best single run. They vary widely among the ${ts.n} best runs (dropout ${fmt(ts.dropout[0], 3)}–${fmt(ts.dropout[1], 3)}, learning rate ${lr(ts.lr[0])}–${lr(ts.lr[1])}), so size mattered most.`,
    'History: carried state in 2 s chunks had the best winner.',
  ];
}

function runNotes(r: TuningRun): string[] {
  const out: string[] = [];
  const a0 = sourceRun('FE_A0'), w50 = sourceRun('FE_cell_w50_full');
  if (r.id === a0?.id) out.push("A0's configuration.");
  else if (r.id === w50?.id) out.push("The 0.5 s window's configuration (second final model).");
  else if (isCellWinner(r)) out.push('The winner of its history.');
  if (r.config === 'anchor') out.push("Last semester's 8 × 2 configuration.");
  if (r.cell === 'w200_full') out.push('The 2 s window had a coarse round only.');
  return out;
}

/** the chosen run's validation nMAE for each person, next to A0's configuration */
function PerPerson({ run }: { run: TuningRun }) {
  const { tokens } = useView();
  const ref = runById(DEFAULT_RUN)!;
  const isRef = run.id === ref.id;
  const people = Object.keys(ref.val);
  const worse = people.filter((p) => run.val[p] > ref.val[p]).length;
  return (
    <SectionCard testId="final-per-person" title="Validation nMAE by person (session 1)"
      description={isRef ? undefined : `Higher than A0's configuration for ${worse} of ${people.length} people.`}>
      <EChart label="Validation nMAE per person for the chosen run and A0's configuration" height={260}
        option={personValOption(people, run.val, isRef ? null : ref.val, ['This run', "A0's configuration"], tokens)} />
    </SectionCard>
  );
}

/** every run against each hyperparameter: the chosen run's history in colour, the run ringed */
function Search({ run, onPick }: { run: TuningRun; onPick: (r: TuningRun) => void }) {
  const { tokens } = useView();
  const isMine = (r: TuningRun) => r.cell === run.cell;
  const isPick = (r: TuningRun) => r.id === run.id;
  const top = useMemo(() => topRuns(10), []);
  const cols: Column<TuningRun>[] = [
    { key: 'cell', label: 'History', render: histName },
    { key: 'config', label: 'Run', render: runName },
    { key: 'size', label: 'Units × layers', align: 'right', render: size },
    { key: 'dropout', label: 'Dropout', align: 'right', render: (r) => fmt(r.dropout, 3) },
    { key: 'lr', label: 'Learning rate', align: 'right', render: (r) => lr(r.lr) },
    { key: 'score', label: 'Validation nMAE', align: 'right', render: (r) => f4(r.score) },
  ];
  const F = [['units', 'Units'], ['layers', 'Layers'], ['dropout', 'Dropout'], ['lr', 'Learning rate']] as const;
  return (
    <SectionCard testId="final-evidence" title="Where it sits in the whole search"
      description={`Each dot is one of the ${RUNS.length} tuning runs. Blue: runs of this history (${histName(run)}); ringed: this run.`}>
      <Stack gap="lg">
        <SimpleGrid cols={{ base: 1, sm: 2 }} spacing="md">
          {F.map(([k, name]) => (
            <div key={k}>
              <Text size="sm" fw={600}>{name}</Text>
              <EChart label={`Validation nMAE of every tuning run against ${name.toLowerCase()}`} height={240} option={factorOption(RUNS, k, isMine, isPick, tokens)} />
            </div>
          ))}
        </SimpleGrid>
        <div>
          <Text size="sm" fw={600} mb={4}>The 10 best runs (click one to show it)</Text>
          <DataTable columns={cols} rows={top} rowKey={(r) => r.id} onRowClick={onPick}
            rowClass={(r) => (r.id === run.id ? 'selected-row' : undefined)} dense minWidth={720} />
        </div>
      </Stack>
    </SectionCard>
  );
}

/** the coarse and fine rounds of the chosen run's history */
function CellSearch({ run, onPick }: { run: TuningRun; onPick: (r: TuningRun) => void }) {
  const cols: Column<TuningRun>[] = [
    { key: 'round', label: 'Round', render: (r) => r.round },
    { key: 'config', label: 'Run', render: (r) => (isCellWinner(r) ? <b>{runName(r)}</b> : runName(r)) },
    { key: 'size', label: 'Units × layers', align: 'right', render: size },
    { key: 'dropout', label: 'Dropout', align: 'right', render: (r) => fmt(r.dropout, 3) },
    { key: 'lr', label: 'Learning rate', align: 'right', render: (r) => lr(r.lr) },
    { key: 'batch', label: 'Batch', align: 'right', render: (r) => r.batch ?? '–' },
    { key: 'score', label: 'Validation nMAE', align: 'right', render: (r) => f4(r.score), sort: (r) => r.score },
    { key: 'mark', label: '', render: (r) => (isCellWinner(r) ? 'history winner' : '') },
  ];
  return (
    <SectionCard testId="final-cell" title={`The search in this history: ${histName(run)}`}
      description="Click a row to show it.">
      <DataTable columns={cols} rows={cellRuns(run.cell)} rowKey={(r) => r.id} onRowClick={onPick}
        rowClass={(r) => (r.id === run.id ? 'selected-row' : undefined)} dense minWidth={820} />
    </SectionCard>
  );
}

/** each history's winner on the targets every history predicts: how A0 was chosen */
function Winners({ run }: { run: TuningRun }) {
  type W = ReturnType<typeof cellWinners>[number];
  const cols: Column<W>[] = [
    { key: 'title', label: 'History winner', render: (r) => (r.chosen ? <b>{r.title} (A0)</b> : r.title) },
    { key: 'score', label: 'Validation nMAE, common targets', align: 'right', render: (r) => f4(r.score) },
  ];
  return (
    <SectionCard testId="final-choice" title="Choosing A0 among the history winners"
      description="Compared on the time points every history predicts; the lowest became A0. This run's history is highlighted.">
      <DataTable columns={cols} rows={cellWinners()} rowKey={(r) => r.cell}
        rowClass={(r) => (r.cell === run.cell ? 'selected-row' : undefined)} dense minWidth={520} />
    </SectionCard>
  );
}

/** D2b: does the session-1 validation order of the history winners match their session-2 order, per person */
function ValidationVsTest() {
  const rho = CONFIRM.val_test_agreement;
  const n = Object.keys(CONFIRM.descriptive).filter((k) => k.startsWith('FE_cell_')).length;
  const rows = Object.entries(rho).filter((x): x is [string, number] => x[1] !== null).map(([person, r]) => ({ person, r }))
    .sort((a, b) => b.r - a.r);
  const cols: Column<{ person: string; r: number }>[] = [
    { key: 'person', label: 'Person', render: (x) => x.person },
    { key: 'r', label: 'Rank agreement (Spearman ρ)', align: 'right', render: (x) => fmt(x.r, 2), sort: (x) => x.r },
  ];
  return (
    <SectionCard testId="final-val-test" title="Does validation predict session 2?"
      description={`Per person, how well the ${n} history winners' session-1 validation errors put them in the same order as their session-2 errors: 1 = the same order, 0 = no relation, below 0 = reversed.`}>
      <Stack gap="sm">
        <DataTable columns={cols} rows={rows} rowKey={(x) => x.person} dense minWidth={360} />
        <Text size="sm">Median ρ {fmt(median(rows.map((x) => x.r)), 2)}. Validation is the end of the same trial, at the same angle and in the same session, so it never sees the change between sessions that session 2 tests.</Text>
      </Stack>
    </SectionCard>
  );
}

interface Row { what: string; a0: ReactNode; w50: ReactNode; why: ReactNode }

/** every setting of both final models, with the reason for each */
function Values() {
  const a = settingOf('FE_A0'), w = settingOf('FE_cell_w50_full');
  const batch = bestPerValue('batch');
  const list = (xs: { value: number; best: number; n: number }[]) => xs.map((x) => `${x.value}: ${f4(x.best)} (${x.n} runs)`).join(' · ');
  const rows: Row[] = [
    { what: 'Memory', a0: 'carried through the trial, trained in 2 s chunks', w50: 'reset at every 0.5 s window',
      why: 'A0: best history winner on validation. 0.5 s: best on session 2 in the sweep.' },
    { what: 'Units × layers', a0: `${a.units} × ${a.layers}`, w50: `${w.units} × ${w.layers}`,
      why: 'Lowest validation error of every size tried; 64 is the cap.' },
    { what: 'Dropout', a0: fmt(a.dropout, 3), w50: fmt(w.dropout, 3),
      why: `From the best run (A0: random draw 6; 0.5 s: fine run 4). Searched 0–0.3; mattered little.` },
    { what: 'Learning rate', a0: lr(a.lr), w50: lr(w.lr),
      why: 'From the best run. Searched 0.0003–0.03 (log); nearby values were no better.' },
    { what: 'Batch', a0: 'none (whole chunks)', w50: String(w.batch),
      why: <>Best per value: {list(batch)}. Carried state trains on whole chunks.</> },
    { what: 'Inputs', a0: '4 EMG envelopes + ankle position, 100 Hz', w50: 'the same',
      why: 'Fixed. GM, GL, SOL, TA envelopes (30–300 Hz band-pass, rectify, 2 Hz low-pass, causal), scaled by session-1 training max.' },
    { what: 'Target', a0: 'active torque', w50: 'the same', why: 'Measured minus passive torque.' },
    { what: 'Training', a0: 'Nadam, squared error, ≤ 400 epochs', w50: 'the same',
      why: 'Fixed. Learning rate halved after 6 flat epochs, early stop after 15, clipnorm 1.0, no shuffling.' },
    { what: 'Seeds', a0: '10–19', w50: '10–14', why: 'Score per person = median over seeds.' },
  ];
  const cols: Column<Row>[] = [
    { key: 'what', label: 'Setting', render: (r) => <b>{r.what}</b>, width: 130 },
    { key: 'a0', label: 'A0 (chosen)', render: (r) => r.a0, width: 190 },
    { key: 'w50', label: '0.5 s window', render: (r) => r.w50, width: 170 },
    { key: 'why', label: 'Why', render: (r) => r.why },
  ];
  return (
    <SectionCard testId="final-values" title="The two final models and why each value"
      description="A0 was chosen on session-1 validation; the 0.5 s window had the lowest session-2 error in the window sweep (exploratory).">
      <DataTable columns={cols} rows={rows} rowKey={(r) => r.what} minWidth={980} />
    </SectionCard>
  );
}
