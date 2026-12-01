import { useEffect, useState, type ReactNode } from 'react';
import { Group, SegmentedControl, Select, Stack, Text, Title } from '@mantine/core';
import { EChart } from '../components/EChart';
import { DataTable, Note, SectionCard, type Column } from '../components/common';
import { personValOption } from '../charts/tuning';
import { PeopleLines } from '../components/PeopleLines';
import { DEFAULT, runsOf, type TuningRun } from '../lib/results';
import { Roadmap } from '../components/Roadmap';
import {
  defaultRun, filtersOf, isCellWinner, MODELS, modelOf, pickRun, rankOf, runById, runOptions, runsOfModel,
  settingOf, valueOf, type FilterKey, type ModelKey,
} from '../lib/tuning';
import { fmt, seedsN } from '../lib/format';
import { useView } from '../state';

const f4 = (v: number | null | undefined) => (v === null || v === undefined || !Number.isFinite(v) ? '–' : v.toFixed(4));
const lr = (v: number | null | undefined) => (v === null || v === undefined ? '–' : String(+v.toPrecision(3)));
const size = (r: { units: number; layers: number }) => `${r.units} × ${r.layers}`;
/** a run described by its values: 64 × 1, dropout 0.004, learning rate 0.00556, batch 64 */
const values = (r: TuningRun) =>
  `${size(r)}, dropout ${fmt(r.dropout, 3)}, learning rate ${lr(r.lr)}${r.batch === null ? '' : `, batch ${r.batch}`}`;

/** the run in the address bar (#page=tuning&run=<id>); anything else opens the 0.5 s window's configuration */
function runFromHash(): TuningRun {
  const id = new URLSearchParams(window.location.hash.replace(/^#/, '')).get('run');
  return (id && runById(id)) || defaultRun('reset');
}

/** Same template as the results page: the switch picks one of the two final models, the filters pick one of its tuning runs, and every
 * section below shows that run. The last section is the model's final values, whatever run is chosen. */
export function HyperparameterTab() {
  const [run, setRun] = useState<TuningRun>(runFromHash);
  const [moved, setMoved] = useState<string[]>([]);
  const model = modelOf(run);
  useEffect(() => {
    const h = `#page=tuning&run=${encodeURIComponent(run.id)}`;
    if (window.location.hash !== h) window.history.replaceState(null, '', h);
  }, [run]);
  const choose = (key: FilterKey, value: string) => {
    const next = pickRun(run, key, value);
    setMoved(filtersOf(model).filter((f) => f.key !== key && valueOf(run, f.key) !== valueOf(next, f.key))
      .map((f) => `${f.label}: ${valueOf(run, f.key)} → ${valueOf(next, f.key)}`));
    setRun(next);
  };
  const select = (r: TuningRun) => { setMoved([]); setRun(r); };
  const rank = rankOf(run);
  return (
    <Stack gap="lg" data-testid="final-page">
      <div className="page-heading">
        <Title order={2}>Hyperparameter tuning</Title>
        <Roadmap />
        <Text size="sm" c="dimmed" mt={6}>
          This tab covers the hyperparameters only: units, layers, dropout, learning rate (and batch for reset windows), tuned
          on session 1. Each tuning run trains on the first 80 % of every session-1 trial and is scored on the rest, after a one-window gap.
        </Text>
      </div>
      <SegmentedControl value={model} onChange={(m) => select(defaultRun(m as ModelKey))} aria-label="Model"
        data-testid="tuning-model" style={{ alignSelf: 'flex-start' }}
        data={(Object.keys(MODELS) as ModelKey[]).map((m) => ({ value: m, label: MODELS[m].kind }))} />
      <Process model={model} />
      <div className="filters" data-testid="final-filters">
        <Group gap="md" wrap="wrap" align="end">
          {filtersOf(model).map((x) => (
            <Select key={x.key} label={x.label} aria-label={x.label} w={130} value={valueOf(run, x.key)} allowDeselect={false}
              data={runOptions(run, x.key)} onChange={(v) => v && choose(x.key, v)} />
          ))}
        </Group>
        <Text size="sm" mt={6} data-testid="run-name">
          Showing: <b>a {run.round} run</b> · validation nMAE {f4(run.score)} (seed 0) · rank {rank.rank} of {rank.of}
          {run.check !== null && <> · {f4(run.check)} over seeds 0 and 1 (seed check)</>}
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
      <Values model={model} />
    </Stack>
  );
}

/** the three rounds, with the model's own numbers */
function Process({ model }: { model: ModelKey }) {
  const runs = runsOfModel(model);
  const coarse = runs.filter((r) => r.round === 'coarse').sort((a, b) => a.score - b.score);
  const fine = runs.filter((r) => r.round === 'fine').sort((a, b) => a.score - b.score);
  const [centre, bestFine] = [coarse[0], fine[0]];
  // the two runs the seed check repeated: the only ones with a second seed, best on seeds 0 and 1 first
  const [first, second] = runs.filter((r) => r.check !== null).sort((a, b) => a.check! - b.check!);
  const reset = settingOf(MODELS.reset.setting);
  const tried = model === 'carried' && fine.some((r) => r.dropout === reset.dropout && r.lr === reset.lr);
  const steps: [string, ReactNode][] = [
    ['Score', <>The mean of the 6 people's validation nMAE.</>],
    ['1. Coarse', <>{coarse.length} configurations spread over units 8, 16, 32 or 64; layers 1 or 2;
      dropout 0–0.3; learning rate 0.0003–0.03{model === 'reset' ? '; batch 32, 64 or 128' : ''}. Every
      window length and the carried model got the same configurations.
      Best: {values(centre)} ({f4(centre.score)}).</>],
    ['2. Fine', <>{fine.length} new configurations near the coarse best, each value picked at random within a narrow
      range around it: learning rate anywhere between a third of and three times the coarse best's ({lr(centre.lr / 3)} to
      {' '}{lr(centre.lr * 3)}; as likely to go down as up), dropout within 0.1 of it, units{model === 'reset' ? ' and batch' : ''} the
      same or the next size up or down, layers unchanged{tried ? ". One of them was the 0.5 s window's values" : ''}. The random
      numbers come from a generator with a fixed seed, set in the protocol before any fine run, so no value was set by hand
      and every draw can be reproduced; each window length got the same draws around its own coarse best. Each
      configuration was trained and scored like the coarse ones.
      Best: {values(bestFine)} ({f4(bestFine.score)}){bestFine.score > centre.score ? '; none beat the coarse best' : ''}.</>],
    ['3. Seed check', <>Uses seeds 0 and 1. The best two of the coarse and fine runs were repeated with seed 1: {values(first)} ({f4(first.check)} over
      seeds 0 and 1) and {values(second)} ({f4(second.check)}). The lower one was kept: the {first.round} one, so the
      learning rate is {lr(first.lr)}.</>],
  ];
  return (
    <SectionCard testId="final-process" title="How the tuning worked">
      <Stack gap={4}>
        {steps.map(([t, body]) => <Text key={t} size="sm"><b>{t}:</b> {body}</Text>)}
      </Stack>
    </SectionCard>
  );
}

function runNotes(r: TuningRun): string[] {
  const out: string[] = [];
  if (isCellWinner(r)) out.push(`The ${MODELS[modelOf(r)].name}'s configuration (picked by the tuning).`);
  if (r.config === 'anchor') out.push("Last semester's 8 × 2 configuration.");
  return out;
}

/** what a run's per-person value is over its seeds: one seed's value, or the mean of two (the median of two values) */
function seedText(run: TuningRun): string {
  const s = run.seeds;
  return s.length === 1 ? `seed ${s[0]}` : s.length === 2 ? `mean of 2 seeds (${s.join(', ')})` : `median over ${seedsN([s.length])}`;
}
const cap = (t: string) => t[0].toUpperCase() + t.slice(1);

/** the chosen run's validation nMAE for each person, next to the model's chosen configuration */
function PerPerson({ run }: { run: TuningRun }) {
  const { tokens } = useView();
  const ref = defaultRun(modelOf(run));
  const isRef = run.id === ref.id;
  const people = Object.keys(ref.val);
  const worse = people.filter((p) => run.val[p] > ref.val[p]).length;
  return (
    <SectionCard testId="final-per-person" title="Validation nMAE by person (session 1)"
      description={`${cap(seedText(run))}.${isRef ? '' : ` Higher than the chosen configuration for ${worse} of ${people.length} people.`}`}>
      <EChart label="Validation nMAE per person for the shown run and the chosen configuration" height={260}
        option={personValOption(people, run.val, isRef ? null : ref.val, ['This run', 'Chosen configuration'], tokens)} />
    </SectionCard>
  );
}

/** the chosen run's validation R² against ankle position, one line per person (colours as on the Window length tab) */
function R2ByPosition({ run }: { run: TuningRun }) {
  const order = runsOf(DEFAULT).map((p) => p.subj);
  const lines = Object.entries(run.r2).map(([subj, v]) => ({ subj, positions: v.positions, values: v.r2 }));
  const over = seedText(run);
  return (
    <SectionCard testId="final-r2" title="R² by position, all people (session 1)"
      description={`On the validation part of each trial (one angle). ${cap(over)}.`}>
      <PeopleLines lines={lines} order={order} m="r2" label="Validation R² against ankle position for every person" over={over} />
    </SectionCard>
  );
}

/** every tuning run of the model, coarse first */
function AllRuns({ run, onPick }: { run: TuningRun; onPick: (r: TuningRun) => void }) {
  const model = modelOf(run);
  const cols: Column<TuningRun>[] = [
    { key: 'round', label: 'Round', render: (r) => r.round, sort: (r) => r.round },
    { key: 'size', label: 'Units × layers', render: (r) => (isCellWinner(r) ? <b>{size(r)}</b> : size(r)) },
    { key: 'dropout', label: 'Dropout', align: 'right', render: (r) => fmt(r.dropout, 3) },
    { key: 'lr', label: 'Learning rate', align: 'right', render: (r) => lr(r.lr) },
    ...(model === 'reset' ? [{ key: 'batch', label: 'Batch', align: 'right', render: (r) => r.batch ?? '–' } as Column<TuningRun>] : []),
    { key: 'score', label: 'Validation nMAE, seed 0', align: 'right', render: (r) => f4(r.score), sort: (r) => r.score },
  ];
  return (
    <SectionCard testId="final-cell" title="Every tuning run" description="Bold: the chosen run. Click a row to show it.">
      <DataTable columns={cols} rows={runsOfModel(model)} rowKey={(r) => r.id} onRowClick={onPick}
        rowClass={(r) => (r.id === run.id ? 'selected-row' : undefined)} dense minWidth={620} />
    </SectionCard>
  );
}

interface Row { what: string; value: ReactNode; why: ReactNode }

/** every hyperparameter of the model, with the reason for each */
function Values({ model }: { model: ModelKey }) {
  const s = settingOf(MODELS[model].setting);
  const chosen = runsOfModel(model).find(isCellWinner)!;
  const rows: Row[] = [
    { what: 'Validation nMAE', value: f4(chosen.check),
      why: `Mean of the 6 people's session-1 validation nMAE over seeds 0 and 1 (the seed check); ${f4(chosen.score)} on seed 0 alone.` },
    { what: 'Units × layers', value: `${s.units} × ${s.layers}`, why: 'From the chosen run; 64 is the cap.' },
    { what: 'Dropout', value: fmt(s.dropout, 3), why: 'From the chosen run. Searched 0–0.3.' },
    { what: 'Learning rate', value: lr(s.lr), why: 'From the chosen run. Searched 0.0003–0.03.' },
    model === 'reset'
      ? { what: 'Batch', value: String(s.batch), why: 'From the chosen run. Searched 32, 64 and 128.' }
      : { what: 'Batch', value: 'One per training trial', why: 'Not tuned: the training trials run side by side, each carrying its own memory.' },
    { what: 'Training', value: 'Nadam, squared error, ≤ 400 epochs',
      why: 'Fixed. Learning rate halved after 6 flat epochs, early stop after 15, clipnorm 1.0, no shuffling.' },
  ];
  const cols: Column<Row>[] = [
    { key: 'what', label: 'Setting', render: (r) => <b>{r.what}</b>, width: 130 },
    { key: 'value', label: MODELS[model].label, render: (r) => r.value, width: 220 },
    { key: 'why', label: 'Why', render: (r) => r.why },
  ];
  return (
    <SectionCard testId="final-values" title={`The ${MODELS[model].name}'s hyperparameters and why`}
      description={model === 'reset'
        ? "Every later run of the 0.5 s window uses these values unchanged: its session-2 runs, the window sweep's reset windows (only the window length changes; one check also divides the learning rate by 3) and the new subjects."
        : "Every later run of the carried model uses these values unchanged: its session-2 runs, the window sweep's carried arms (only the training window changes) and the new subjects."}>
      <DataTable columns={cols} rows={rows} rowKey={(r) => r.what} minWidth={820} />
    </SectionCard>
  );
}
