import { useEffect, useMemo, useState } from 'react';
import { Accordion, Button, Code, CopyButton, Group, Select, SimpleGrid, Stack, Text, Title } from '@mantine/core';
import { EChart } from '../components/EChart';
import { DataTable, Note, SectionCard, type Column } from '../components/common';
import { runtimeOption } from '../charts/study';
import { PeopleLines } from '../components/PeopleLines';
import { SweepSection } from './Sweep';
import { changedParams, choiceOf, DEFAULT, entry, PARAMS, pickable, personScore, pickFor, runsOf, scoreFrom, scoreCI,
  settingOf, timesOf, optionsOf, worstR2, type PersonRuns } from '../lib/results';
import { ciLevelText, type MedianCI } from '../lib/boxstats';
import { MachineInfo } from '../components/MachineInfo';
import { median } from '../lib/stats';
import { useView } from '../state';
import { waveOption, type WaveLine } from '../charts/options';
import { STUDY_WAVES, WAVE_SPAN, type Waves } from '../lib/studyWaves';
import { fmt, posLabel, secs } from '../lib/format';
import { HELP_SECTIONS } from '../content/help';
import { armOf, WS } from '../lib/windowSweep';
import { SINE } from '../lib/sine';
import { CODE_REPO, RUNS_REPO } from '../content/repos';

const f1 = (v: number) => (Number.isFinite(v) ? v.toFixed(1) : '–');
const plural = (n: number, w: string) => `${n} ${w}${n === 1 ? '' : 's'}`;
/** "median [lo, hi]"; no interval for a single seed */
const withCI = (v: number, c: MedianCI | null, d: number) => (Number.isFinite(v) ? v.toFixed(d) : '–') + (c && Number.isFinite(c.lo) ? ` [${c.lo.toFixed(d)}, ${c.hi.toFixed(d)}]` : '');
const seedRange = (s: number[]) => (s.length === 1 ? `seed ${s[0]}` : `seeds ${Math.min(...s)}–${Math.max(...s)}`);

/** the setting in the address bar (#setting=<id>); anything else (an old link, a typo) opens the carried model */
function settingFromHash(): string {
  const id = new URLSearchParams(window.location.hash.replace(/^#/, '')).get('setting');
  return id && pickable(id) ? id : DEFAULT;
}

/** One template: the filters choose a main-study setting; every section below shows that setting. */
export function StudyTab() {
  const [pick, setPickRaw] = useState<string>(settingFromHash);
  const [moved, setMoved] = useState<string[]>([]);
  useEffect(() => {
    const h = `#setting=${encodeURIComponent(pick)}`;
    if (window.location.hash !== h) window.history.replaceState(null, '', h);
  }, [pick]);
  useEffect(() => {
    const onHash = () => {
      if (new URLSearchParams(window.location.hash.replace(/^#/, '')).get('page')) return;   // the app is switching tabs
      const id = settingFromHash();
      const h = `#setting=${encodeURIComponent(id)}`;
      if (window.location.hash !== h) window.history.replaceState(null, '', h);   // an old link shows what it opened
      setPickRaw(id);
      setMoved([]);
    };
    window.addEventListener('hashchange', onHash);
    return () => window.removeEventListener('hashchange', onHash);
  }, []);
  const choose = (key: string, value: string) => {
    const next = pickFor(pick, key, value);
    setMoved(changedParams(pick, next, key));
    setPickRaw(next);
  };
  const e = entry(pick);
  const st = settingOf(pick);
  const people = useMemo(() => runsOf(pick), [pick]);
  const seeds = [...new Set(people.flatMap((p) => p.seeds))].sort((a, b) => a - b);
  const notes: string[] = [];
  if (seeds.length === 1) notes.push(`One run per person (${seedRange(seeds)}): no interval can be given, and the run shown is the only run.`);
  const from = scoreFrom(pick);
  if (from.some((v) => v > 1.0)) notes.push(`Scored from ${from.map(secs).join(', ')} s into each trial, where this window makes its first prediction (other settings from 1 s), so its numbers cover fewer samples per trial.`);
  if (st.kind === 'sweep') notes.push(`${choiceOf(pick).fixed ?? ''} Seeds 10–14 (window sweep, run after the main study).`);
  const arm = armOf(pick), div = arm ? WS.diverged[arm] : null;
  if (div && div.n) notes.push(`${div.n} of ${div.of} runs of this setting diverged (validation loss became NaN); they are kept, scored from the weights restored before the NaN (window sweep section below).`);
  return (
    <Stack gap="lg" data-testid="study-page">
      <div className="page-heading">
        <Title order={2}>Runs</Title>
        <Text size="sm" c="dimmed">
          Pick a setting by its memory and window length. Every model learns from session 1 and is tested on session 2. The sections below show
          that setting's session-2 results, how it compares with the other window lengths, and how to re-run it.
        </Text>
      </div>
      <Help />
      <div className="filters" data-testid="filters">
        <Group gap="md" wrap="wrap" align="end">
          {PARAMS.map((x) => (
            <Select key={x.key} label={x.label} aria-label={x.label} w={170} value={e.params[x.key]} allowDeselect={false}
              data={optionsOf(pick, x.key)} onChange={(v) => v && choose(x.key, v)} />
          ))}
        </Group>
        <Text size="sm" mt={6} data-testid="setting-name">
          Showing: <b>{e.title}</b>{st.units ? ` · ${st.units} units × ${plural(st.layers ?? 0, 'layer')}` : ''} · {people.length} people · {seedRange(seeds)} per person
          {' '}· median session-2 error <b>{fmt(median(people.map((p) => personScore(p, 'nmae'))), 3)} nMAE</b> ({fmt(median(people.map((p) => personScore(p, 'mae'))), 2)} Nm)
        </Text>
      </div>
      <Stack gap={4} mt={-8}>
        {moved.length > 0 && (
          <Text size="sm" data-testid="setting-moved">
            Only the run combinations can be chosen, so the filters below it changed: {moved.join('; ')}.
          </Text>
        )}
        {notes.length > 0 && (
          <Stack gap={4} data-testid="setting-notes">
            {notes.map((n) => <Note key={n}>{n}</Note>)}
          </Stack>
        )}
        <Text size="xs" c="dimmed">
          Target: active torque, the measured torque minus the passive torque at each sample's angle. The passive torque comes from that session's relaxed holds (CH, EG, HM, JM), the trial worksheet's values for each session (YES) or the experiment sheet's values, one table for both sessions (IES).
        </Text>
      </Stack>
      <AllPeople people={people} m="nmae" from={from} />
      <AllPeople people={people} m="r2" />
      <WorstPositions id={pick} people={people} />
      <SweepSection id={pick} />
      <Reproduce id={pick} people={people} />
      <Details id={pick} />
    </Stack>
  );
}

/** setup details, collapsed: mounted only when open, so the charts inside get their real width */
function Details({ id }: { id: string }) {
  const [open, setOpen] = useState<string | null>(null);
  return (
    <Accordion variant="contained" value={open} onChange={setOpen} data-testid="study-details">
      <Accordion.Item value="details">
        <Accordion.Control><Text fw={600}>Training time and computer</Text></Accordion.Control>
        <Accordion.Panel>
          {open === 'details' && (
            <Stack gap="lg">
              <RunTime id={id} />
              <SectionCard testId="study-machine" title="Processing capabilities">
                <MachineInfo />
              </SectionCard>
            </Stack>
          )}
        </Accordion.Panel>
      </Accordion.Item>
    </Accordion>
  );
}

/** how to navigate and read the page */
function Help() {
  return (
    <Accordion variant="contained" data-testid="help">
      <Accordion.Item value="help">
        <Accordion.Control>How to use this page</Accordion.Control>
        <Accordion.Panel>
          <Stack gap="md">
            {HELP_SECTIONS.map((sec, i) => (
              <div key={i}>
                {sec.title && <Text fw={600} size="sm" mb={4}>{sec.title}</Text>}
                <Stack gap={4}>
                  {sec.items.map(([term, text]) => (
                    <Text key={term} size="sm"><b>{term}</b> · {text}</Text>
                  ))}
                </Stack>
              </div>
            ))}
          </Stack>
        </Accordion.Panel>
      </Accordion.Item>
    </Accordion>
  );
}

interface Row { subj: string; nmae: number; mae: number; r2: number; worst: number; peak: number; nmaeCI: MedianCI | null; maeCI: MedianCI | null; r2CI: MedianCI | null }

/** every person on one chart against ankle position (median over seeds); the nMAE card also holds the table */
export function AllPeople({ people, m, from = [], order: given }: { people: PersonRuns[]; m: 'nmae' | 'r2'; from?: number[]; order?: string[] }) {
  // colours follow the person's place in the study, so a filter never repaints anyone
  const studyOrder = useMemo(() => runsOf(DEFAULT).map((p) => p.subj), []);
  const order = given ?? studyOrder;
  const lines = people.map((p) => ({ subj: p.subj, positions: p.positions, values: m === 'nmae' ? p.nmae : p.r2, ...(m === 'nmae' ? { mae: p.mae } : {}) }));
  const nmae = m === 'nmae';
  return (
    <SectionCard testId={`study-all-${m}`} title={nmae ? 'nMAE by position, all people (session 2)' : 'R² by position, all people (session 2)'}>
      {nmae && <NmaeSteps />}
      <PeopleLines lines={lines} order={order} m={m} label={`${nmae ? 'nMAE' : 'R²'} against ankle position for every person`} />
      {nmae && <Summary people={people} from={from} />}
    </SectionCard>
  );
}

/** how a person's nMAE is computed, step by step */
function NmaeSteps() {
  const steps = [
    ['Scale', "the 99th percentile of the person's measured active torque (absolute value) on session 2."],
    ['Each position', 'the mean absolute error of one run on that trial, from the scoring start, divided by the scale. The chart shows this, median over seeds.'],
    ['Each run', 'the mean over the person\'s positions.'],
    ['The person', 'the median over seeds. The headline above is the median over people.'],
  ];
  return (
    <Stack gap={2} mb="sm" data-testid="nmae-steps">
      <Text size="sm" fw={600}>How a person's nMAE is computed</Text>
      {steps.map(([k, v], i) => <Text key={k} size="sm">{i + 1}. <b>{k}</b>: {v}</Text>)}
    </Stack>
  );
}

/** one row per person: nMAE (the pre-registered metric), MAE, R² over positions and at the worst one, peak torque */
function Summary({ people, from }: { people: PersonRuns[]; from: number[] }) {
  const rows: Row[] = people.map((p) => ({
    subj: p.subj, nmae: personScore(p, 'nmae'), mae: personScore(p, 'mae'), r2: personScore(p, 'r2'), worst: worstR2(p),
    peak: Math.max(...p.peaks.filter(Number.isFinite)), nmaeCI: scoreCI(p, 'nmae'), maeCI: scoreCI(p, 'mae'), r2CI: scoreCI(p, 'r2'),
  }));
  rows.push({ subj: 'Median', nmae: median(rows.map((r) => r.nmae)), mae: median(rows.map((r) => r.mae)), r2: median(rows.map((r) => r.r2)),
    worst: median(rows.map((r) => r.worst)), peak: median(rows.map((r) => r.peak)), nmaeCI: null, maeCI: null, r2CI: null });
  const levels = ciLevelText(people.map((p) => p.seeds.length));
  const cols: Column<Row>[] = [
    { key: 'subj', label: 'Person', render: (r) => (r.subj === 'Median' ? <b>{r.subj}</b> : r.subj) },
    { key: 'nmae', label: 'nMAE', align: 'right', render: (r) => withCI(r.nmae, r.nmaeCI, 3) },
    { key: 'mae', label: 'MAE (Nm)', align: 'right', render: (r) => withCI(r.mae, r.maeCI, 2) },
    { key: 'r2', label: 'R², median of positions', align: 'right', render: (r) => withCI(r.r2, r.r2CI, 2) },
    { key: 'worst', label: 'R², worst position', align: 'right', render: (r) => fmt(r.worst) },
    { key: 'peak', label: 'Peak torque (Nm)', align: 'right', render: (r) => f1(r.peak) },
  ];
  return (
    <Accordion variant="contained" mt="md">
      <Accordion.Item value="table">
        <Accordion.Control><Text fw={600} size="sm">The numbers per person (table)</Text></Accordion.Control>
        <Accordion.Panel>
          <Text size="sm" mb="sm">Per person, the median over seeds. Every run is scored from {from.map(secs).join(', ')} s after each trial's start. nMAE (the pre-registered metric):
        the MAE at each position divided by the 99th percentile of the person's measured active torque on session 2, then the mean over positions.
        MAE (Nm): the same without the division. R²: within each position (one trial at one angle); the median of the positions hides the bad ones, so
        the worst position is shown too (per seed the lowest R², then the median over seeds). Peak torque: the largest |measured torque| of the
        predicted target over the scored samples. [ ]: interval for the median over seeds ({levels ? <>covers {levels}; none with 1 seed</> : 'no interval with 1 seed'}); it shows training
        randomness only. Median: the plain median of the {people.length} people.</Text>
          <DataTable columns={cols} rows={rows} rowKey={(r) => r.subj} dense minWidth={900} />
        </Accordion.Panel>
      </Accordion.Item>
    </Accordion>
  );
}

/** one command with a copy button */
export function Cmd({ label, cmd }: { label: string; cmd: string }) {
  return (
    <div>
      <Group justify="space-between" mb={4}>
        <Text size="sm" fw={600}>{label}</Text>
        <CopyButton value={cmd}>{({ copied, copy }) => <Button size="compact-xs" variant="light" onClick={copy}>{copied ? 'Copied' : 'Copy'}</Button>}</CopyButton>
      </Group>
      <Code block>{cmd}</Code>
    </div>
  );
}

/** the commands that re-run this setting, with what they need */
function Reproduce({ id, people }: { id: string; people: PersonRuns[] }) {
  const seeds = [...new Set(people.flatMap((p) => p.seeds))].sort((a, b) => a - b);
  const subjects = people.map((p) => p.subj);
  const cell = settingOf(id).cell;
  const shared = id === DEFAULT && cell ? seeds.filter((s) => s <= 12) : [];
  const own = seeds.filter((s) => !shared.includes(s));
  const queue = (exp: string, sd: number[]) => `.venv/bin/python -m EXPERIMENTS.pipeline.run_queue --exps ${exp} --subjects ${subjects.join(' ')} --seeds ${sd.join(' ')} --workers 6`;
  const one = `.venv/bin/python -m EXPERIMENTS.pipeline.run --exp ${id} --subject ${subjects[0] ?? 'JM'} --seed ${own[0] ?? 10}`;
  const update = 'git checkout main && .venv/bin/python -m EXPERIMENTS.analysis.build_dashboard';
  const reproduced = SINE
    ? `${Object.keys(SINE.reproduction.max_abs_diff_nm).length} replication runs were trained again for the sine follow-up and matched their first predictions within ${SINE.tolerance_nm} Nm (${SINE.reproduction.not_reproduced.length} did not).`
    : 'Runs use 1 thread and a fixed seed, so a re-run should give the same predictions; this has not been checked run by run.';
  return (
    <SectionCard testId="study-reproduce" title="How to reproduce this setting"
      description="The commands below re-run this setting from the repository root, on the code its runs were made with; today's code may not give the same predictions.">
      <Stack gap="md">
        <Stack gap={4}>
          <Text size="sm"><b>1. Code and software</b> · the code the runs were made with, which is in the fork {RUNS_REPO} (each run's JSON records which version; check it out in a clone of the fork), and a .venv with the versions these runs used (shown under Processing capabilities). {CODE_REPO} holds today's code only.</Text>
          <Text size="sm"><b>2. Recordings</b> · the .flb files are participant data and are not in git. Point EMG_DATA_DIR at the folder holding them (<Code>export EMG_DATA_DIR=/path/to/recordings</Code>).</Text>
          <Text size="sm"><b>3. Run</b> · the queue skips runs whose results already exist: move the existing results away first to train them again. A run made on uncommitted code is recorded as such, and the analyses leave it out. {reproduced}</Text>
        </Stack>
        {shared.length > 0 && cell && <Cmd label={`Seeds ${shared.join(', ')} (the runs of FE_cell_${cell}, the same configuration)`} cmd={queue(`FE_cell_${cell}`, shared)} />}
        <Cmd label={shared.length ? `Seeds ${own.join(', ')}` : 'Every run of this setting'} cmd={queue(id, own)} />
        <Cmd label="One run (one person, one seed)" cmd={one} />
        <Cmd label="Then update this page (back on main)" cmd={update} />
      </Stack>
    </SectionCard>
  );
}

/** per person, the 2 positions with the lowest median R²: measured torque against the best and the worst run there */
export function WorstPositions({ id, people, waves = STUDY_WAVES, target = entry(id).target === 'total' ? 'total torque (Nm)' : 'active torque (Nm)' }: { id: string; people: PersonRuns[]; waves?: Waves; target?: string }) {
  const { tokens } = useView();
  const { positions: worstPositions, seeds: seedCount, curves: worstWaves } = waves;
  const shown = people.filter((p) => worstPositions(id, p.subj).length);
  return (
    <SectionCard testId="study-waves" title="Measured and predicted torque at the worst positions"
      description="For each person, the 2 positions with the lowest median R², with the best and worst seed at each.">
      {shown.length ? (
        <SimpleGrid cols={1} spacing="lg">
          {shown.map((p) => (
            <div key={p.subj} className="subject-plot">
              <Text size="md" fw={600} mb={4}>{p.subj} <Text span size="sm" c="dimmed" fw={400}>· {plural(seedCount(id, p.subj), 'seed')}</Text></Text>
              <SimpleGrid cols={{ base: 1, lg: 2 }} spacing="md">
                {worstPositions(id, p.subj).map((b, i) => {
                  const w = worstWaves(id, p.subj, i);
                  if (!w) return null;
                  const single = seedCount(id, p.subj) === 1;
                  const lines: WaveLine[] = [
                    { name: 'measured', color: tokens.ink, width: 1.8, data: w.measured.v, time: w.measured.t },
                    { name: single ? `predicted · seed ${b.best.seed}` : `best · seed ${b.best.seed}`, color: tokens.a, width: 1.4, data: w.best.v, time: w.best.t },
                    ...(single ? [] : [{ name: `worst · seed ${b.worst.seed}`, color: tokens.b, width: 1.4, data: w.worst.v, time: w.worst.t }]),
                  ];
                  return (
                    <div key={b.k}>
                      <Text size="sm" fw={600}>{posLabel(b.pos, 3)} rad · {single ? 'R²' : 'median R²'} {fmt(b.median_r2)}</Text>
                      <Text size="xs" c="dimmed" className="num" mb={4}>
                        {single ? `Only run: R² ${fmt(b.best.r2)}, MAE ${fmt(b.best.mae)} Nm`
                          : `Best: R² ${fmt(b.best.r2)}, MAE ${fmt(b.best.mae)} Nm · Worst: R² ${fmt(b.worst.r2)}, MAE ${fmt(b.worst.mae)} Nm`}
                      </Text>
                      <EChart label={`${p.subj} at ${posLabel(b.pos, 3)} rad: measured torque and the best and worst run`} height={300}
                        option={waveOption(WAVE_SPAN, lines, tokens, false, target)} />
                    </div>
                  );
                })}
              </SimpleGrid>
            </div>
          ))}
        </SimpleGrid>
      ) : (
        <Text size="sm" c="dimmed">No predictions were exported for this experiment.</Text>
      )}
    </SectionCard>
  );
}

/** training time of every run, median per person */
function RunTime({ id }: { id: string }) {
  const { people } = useMemo(() => timesOf(id), [id]);
  return <RunTimeCard people={people} />;
}

/** training time of every run, median per person */
export function RunTimeCard({ people }: { people: { subj: string; seeds: number[]; seconds: number[] }[] }) {
  const { tokens } = useView();
  return (
    <SectionCard testId="study-runtime" title="Training time per run (min)">
      {people.length
        ? <EChart label="Training time per run, every seed per person" height={320} option={runtimeOption(people, tokens)} />
        : <Text size="sm" c="dimmed">No training times were saved for this experiment.</Text>}
    </SectionCard>
  );
}
