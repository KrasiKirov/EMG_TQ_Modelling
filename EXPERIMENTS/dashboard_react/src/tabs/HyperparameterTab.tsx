import { useEffect, useState, type ReactNode } from 'react';
import { Group, Select, Stack, Text, Title } from '@mantine/core';
import { EChart } from '../components/EChart';
import { DataTable, Note, SectionCard, type Column } from '../components/common';
import { Takeaway } from '../components/Takeaway';
import { personValOption } from '../charts/tuning';
import { PeopleLines } from '../components/PeopleLines';
import { DEFAULT, runsOf, type TuningRun } from '../lib/results';
import {
  bestPerValue, DEFAULT_RUN, FILTERS, isCellWinner, pickRun, rankOf, ranked, runById, runOptions, RUNS,
  settingOf, valueOf, type FilterKey,
} from '../lib/tuning';
import { fmt } from '../lib/format';
import { useView } from '../state';

const f4 = (v: number | null | undefined) => (v === null || v === undefined || !Number.isFinite(v) ? '–' : v.toFixed(4));
const lr = (v: number | null | undefined) => (v === null || v === undefined ? '–' : String(+v.toPrecision(3)));
const size = (r: TuningRun) => `${r.units} × ${r.layers}`;
/** a run described by its values: 64 × 1, dropout 0.004, learning rate 0.00556, batch 64 */
const values = (r: TuningRun) => `${size(r)}, dropout ${fmt(r.dropout, 3)}, learning rate ${lr(r.lr)}, batch ${r.batch}`;

/** the run in the address bar (#page=tuning&run=<id>); anything else opens the 0.5 s window's configuration */
function runFromHash(): TuningRun {
  const id = new URLSearchParams(window.location.hash.replace(/^#/, '')).get('run');
  return (id && runById(id)) || runById(DEFAULT_RUN)!;
}

/** the 0.5 s window's network and the carried model's, read from the page data */
const W = settingOf('FE_cell_w50_full');
const CARRIED = settingOf('FE_A0');

/** Same template as the results page: the filters choose one tuning run of the 0.5 s window; every section below shows
 * that run. The last section is the 0.5 s window's final values, whatever is chosen. */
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
          How the 0.5 s window's network was tuned: {RUNS.length} tuning runs, each scored on session-1 validation only.
          The filters pick a run; the page opens on the one the 0.5 s window uses.
        </Text>
      </div>
      <Note>
        The carried model was tuned the same way on its own runs and kept its own values ({CARRIED.units} × {CARRIED.layers}, dropout {CARRIED.dropout}, learning rate {CARRIED.lr}).
        The reset windows of other lengths in the window sweep reuse the 0.5 s window's network unchanged.
        The 0.5 s window became a final model after the window sweep, where it had the lowest session-2 error.
      </Note>
      <Takeaway title={`Why the 0.5 s window is ${W.units} × ${W.layers}, dropout ${W.dropout}, learning rate ${W.lr}, batch ${W.batch}`} lines={whyLines()} testId="final-headline" />
      <Process />
      <div className="filters" data-testid="final-filters">
        <Group gap="md" wrap="wrap" align="end">
          {FILTERS.map((x) => (
            <Select key={x.key} label={x.label} aria-label={x.label} w={130} value={valueOf(run, x.key)} allowDeselect={false}
              data={runOptions(run, x.key)} onChange={(v) => v && choose(x.key, v)} />
          ))}
        </Group>
        <Text size="sm" mt={6} data-testid="run-name">
          Showing: <b>a {run.round} run</b> · validation nMAE {f4(run.score)} · rank {rank.rank} of {rank.of}
        </Text>
      </div>
      <Stack gap={4} mt={-8}>
        {moved.length > 0 && (
          <Text size="sm" data-testid="run-moved">Moved to the nearest run that exists: {moved.join('; ')}.</Text>
        )}
        {runNotes(run).map((n) => <Note key={n}>{n}</Note>)}
      </Stack>
      <PerPerson run={run} />
      <R2ByPosition run={run} />
      <AllRuns run={run} onPick={select} />
      <Values />
    </Stack>
  );
}

/** step by step: how a configuration was drawn, refined and chosen, with the 0.5 s window's own numbers */
function Process() {
  const runs = RUNS;
  const coarse = runs.filter((r) => r.round === 'coarse').sort((a, b) => a.score - b.score);
  const fine = runs.filter((r) => r.round === 'fine');
  const centre = coarse[0];
  const [first, second] = ranked();
  const winner = runs.find(isCellWinner)!;
  const lrLo = Math.max(0.0003, centre.lr / 3), lrHi = Math.min(0.03, centre.lr * 3);
  const dLo = Math.max(0, centre.dropout - 0.1), dHi = Math.min(0.3, centre.dropout + 0.1);
  const sameSize = size(first) === size(second);
  const steps: [string, ReactNode][] = [
    ['Score', <>Train on the first 80 % of each session-1 trial, predict the last 20 % (after a gap). Score = mean over people of log nMAE.</>],
    ['1. Coarse', <>6 random configurations: units 8–64, layers 1–2, <b>dropout uniform 0–0.3</b>, <b>learning rate log-uniform 0.0003–0.03</b>, batch 32–128. Plus last semester's 8 × 2.</>],
    ['2. Fine', <>4 configurations around the best coarse one: learning rate ×/÷ 3, dropout ± 0.1, units and batch the same or one step either side.</>],
    ['3. Seed check', <>The best 2 get a second seed. Winner: the smallest network within one standard error of the best; if equal size, the lower score.</>],
  ];
  return (
    <SectionCard testId="final-process" title="How the tuning worked"
      description="Configurations are drawn whole; nothing was tuned one value at a time.">
      <Stack gap="md">
        <Stack gap={4}>
          {steps.map(([t, body]) => <Text key={t} size="sm"><b>{t}:</b> {body}</Text>)}
        </Stack>
        <div className="takeaway">
          <Text size="sm" fw={700} mb={4}>Where the 0.5 s window's values came from</Text>
          <Stack gap={4}>
            <Text size="sm">Coarse: the best of {coarse.length} runs ({values(centre)}) scored {f4(centre.score)}.</Text>
            <Text size="sm">Fine: {fine.length} runs with learning rate {lr(lrLo)}–{lr(lrHi)} and dropout {fmt(dLo, 3)}–{fmt(dHi, 3)} scored {fine.map((r) => f4(r.score)).join(', ')}.</Text>
            <Text size="sm">Seed check: the best {first.round} run ({f4(first.score)}) against the best {second.round} run ({f4(second.score)}), {sameSize ? `both ${size(first)}, so the lower score won` : 'the smaller within one standard error won'}: {values(winner)}.</Text>
          </Stack>
        </div>
      </Stack>
    </SectionCard>
  );
}

/** the headline: what the runs say about each value */
function whyLines(): string[] {
  const u = bestPerValue('units'), l = bestPerValue('layers'), b = bestPerValue('batch');
  const list = (xs: { value: number; best: number }[]) => xs.map((x) => `${x.value}: ${f4(x.best)}`).join(', ');
  return [
    `Units: best score per size ${list(u)}. 64 is best and the largest allowed (the cap), so the best size may lie above the range searched.`,
    `Layers: best 1-layer ${f4(l.find((x) => x.value === 1)?.best)}, best 2-layer ${f4(l.find((x) => x.value === 2)?.best)}.`,
    `Batch: best score per size ${list(b)}.`,
    'Dropout and learning rate: the values of the best run.',
  ];
}

function runNotes(r: TuningRun): string[] {
  const out: string[] = [];
  if (isCellWinner(r)) out.push("The 0.5 s window's configuration (chosen by the tuning).");
  if (r.config === 'anchor') out.push("Last semester's 8 × 2 configuration.");
  return out;
}

/** the chosen run's validation nMAE for each person, next to the 0.5 s window's configuration */
function PerPerson({ run }: { run: TuningRun }) {
  const { tokens } = useView();
  const ref = runById(DEFAULT_RUN)!;
  const isRef = run.id === ref.id;
  const people = Object.keys(ref.val);
  const worse = people.filter((p) => run.val[p] > ref.val[p]).length;
  return (
    <SectionCard testId="final-per-person" title="Validation nMAE by person (session 1)"
      description={isRef ? undefined : `Higher than the 0.5 s window's configuration for ${worse} of ${people.length} people.`}>
      <EChart label="Validation nMAE per person for the chosen run and the 0.5 s window's configuration" height={260}
        option={personValOption(people, run.val, isRef ? null : ref.val, ['This run', "0.5 s window's configuration"], tokens)} />
    </SectionCard>
  );
}

/** the chosen run's validation R² against ankle position, one line per person (colours as on the Runs tab) */
function R2ByPosition({ run }: { run: TuningRun }) {
  const order = runsOf(DEFAULT).map((p) => p.subj);
  const lines = Object.entries(run.r2).map(([subj, v]) => ({ subj, positions: v.positions, values: v.r2 }));
  return (
    <SectionCard testId="final-r2" title="R² by position, all people (session 1)"
      description="On the validation part of each trial (one angle). Median over the run's seeds.">
      <PeopleLines lines={lines} order={order} m="r2" label="Validation R² against ankle position for every person" />
    </SectionCard>
  );
}

/** every tuning run, coarse first */
function AllRuns({ run, onPick }: { run: TuningRun; onPick: (r: TuningRun) => void }) {
  const cols: Column<TuningRun>[] = [
    { key: 'size', label: 'Units × layers', render: (r) => (isCellWinner(r) ? <b>{size(r)}</b> : size(r)) },
    { key: 'dropout', label: 'Dropout', align: 'right', render: (r) => fmt(r.dropout, 3) },
    { key: 'lr', label: 'Learning rate', align: 'right', render: (r) => lr(r.lr) },
    { key: 'batch', label: 'Batch', align: 'right', render: (r) => r.batch ?? '–' },
    { key: 'score', label: 'Validation nMAE', align: 'right', render: (r) => f4(r.score), sort: (r) => r.score },
    { key: 'mark', label: '', render: (r) => (isCellWinner(r) ? 'chosen' : r.config === 'anchor' ? "last semester's" : '') },
  ];
  return (
    <SectionCard testId="final-cell" title="Every tuning run" description="Click a row to show it.">
      <DataTable columns={cols} rows={RUNS} rowKey={(r) => r.id} onRowClick={onPick}
        rowClass={(r) => (r.id === run.id ? 'selected-row' : undefined)} dense minWidth={820} />
    </SectionCard>
  );
}

interface Row { what: string; value: ReactNode; why: ReactNode }

/** every hyperparameter of the 0.5 s window, with the reason for each */
function Values() {
  const rows: Row[] = [
    { what: 'Units × layers', value: `${W.units} × ${W.layers}`, why: 'Lowest validation error of every size tried; 64 is the cap.' },
    { what: 'Dropout', value: fmt(W.dropout, 3), why: 'From the best run. Searched 0–0.3.' },
    { what: 'Learning rate', value: lr(W.lr), why: 'From the best run. Searched 0.0003–0.03 (log).' },
    { what: 'Batch', value: String(W.batch), why: 'From the best run. Searched 32, 64 and 128.' },
    { what: 'Inputs', value: '4 EMG envelopes + ankle position, 100 Hz',
      why: 'Fixed. GM, GL, SOL, TA envelopes (30–300 Hz band-pass, rectify, 2 Hz low-pass, causal), scaled by session-1 training max.' },
    { what: 'Target', value: 'active torque', why: 'Measured minus passive torque.' },
    { what: 'Training', value: 'Nadam, squared error, ≤ 400 epochs',
      why: 'Fixed. Learning rate halved after 6 flat epochs, early stop after 15, clipnorm 1.0, no shuffling.' },
    { what: 'Seeds', value: '10–14', why: 'Score per person = median over seeds.' },
  ];
  const cols: Column<Row>[] = [
    { key: 'what', label: 'Setting', render: (r) => <b>{r.what}</b>, width: 130 },
    { key: 'value', label: '0.5 s window', render: (r) => r.value, width: 220 },
    { key: 'why', label: 'Why', render: (r) => r.why },
  ];
  return (
    <SectionCard testId="final-values" title="The 0.5 s window's hyperparameters and why">
      <DataTable columns={cols} rows={rows} rowKey={(r) => r.what} minWidth={820} />
    </SectionCard>
  );
}
