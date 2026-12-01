import { useEffect, useMemo, useState, type ReactNode } from 'react';
import { TabLink } from '../components/TabLink';
import { Accordion, Button, Code, CopyButton, Group, Select, SimpleGrid, Stack, Text, Title } from '@mantine/core';
import { EChart } from '../components/EChart';
import { DataTable, Note, SectionCard, type Column } from '../components/common';
import { runtimeOption } from '../charts/study';
import { PeopleLines } from '../components/PeopleLines';
import { changedParams, choiceOf, DEFAULT, entry, PARAMS, pickable, personScore, pickFor, runsOf, scoreFrom, scoreCI,
  settingOf, timesOf, optionsOf, worstR2, type PersonRuns } from '../lib/results';
import { ciLevelText, type MedianCI } from '../lib/boxstats';
import { median } from '../lib/stats';
import { useView } from '../state';
import { waveOption, type WaveLine } from '../charts/options';
import { STUDY_WAVES, WAVE_SPAN, type Waves } from '../lib/studyWaves';
import { fmt, posLabel, secs, seedsN } from '../lib/format';
import { HELP_SECTIONS } from '../content/help';
import { SINE } from '../lib/sine';
import { armOf, WS } from '../lib/windowSweep';
import { SweepSection } from './Sweep';
import { WindowChoice } from '../components/WindowChoice';
import { MODELS } from '../lib/tuning';
import { CODE_REPO, RUNS_REPO } from '../content/repos';
import { startingWeights, type SeedStart } from '../lib/seedWeights';

const f1 = (v: number) => (Number.isFinite(v) ? v.toFixed(1) : '–');
const plural = (n: number, w: string) => `${n} ${w}${n === 1 ? '' : 's'}`;
/** "median [lo, hi]"; no interval for a single seed */
const withCI = (v: number, c: MedianCI | null, d: number) => (Number.isFinite(v) ? v.toFixed(d) : '–') + (c && Number.isFinite(c.lo) ? ` [${c.lo.toFixed(d)}, ${c.hi.toFixed(d)}]` : '');
const seedRange = (s: number[]) => (s.length === 1 ? `1 seed (${s[0]})` : `${s.length} seeds (${Math.min(...s)}–${Math.max(...s)})`);

/** the two final models: the 0.5 s reset window (the tab opens on it) and the carried 2 s model (A0, the session-1 pick) */
const OPENS_ON = MODELS.reset.setting;
const CARRIED = DEFAULT;

/** the setting in the address bar (#setting=<id>); anything else (an old link, a typo) opens the 0.5 s window */
function settingFromHash(): string {
  const id = new URLSearchParams(window.location.hash.replace(/^#/, '')).get('setting');
  return id && pickable(id) ? id : OPENS_ON;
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
  const notes: ReactNode[] = [];
  if (seeds.length === 1) notes.push(`One run per person (${seedRange(seeds)}): no interval can be given, and the run shown is the only run.`);
  const from = scoreFrom(pick);
  if (from.some((v) => v > 1.0)) notes.push(`Scored from ${from.map(secs).join(', ')} s into each trial, where this window makes its first prediction (other settings from 1 s), so its numbers cover fewer samples per trial.`);
  if (st.kind === 'sweep') notes.push(`${choiceOf(pick).fixed ?? ''} Seeds 10–14 (window sweep, run after the main study).`);
  const arm = armOf(pick), div = arm ? WS.diverged[arm] : null;
  if (div && div.n) notes.push(`${div.n} of ${div.of} runs of this setting diverged (validation loss became NaN); as registered, they are kept, scored from the weights restored before the NaN.`);
  if (pick === OPENS_ON) notes.push(<>One of the two final models (see the <TabLink to="final" /> tab): the lowest session-2 error in the
    window sweep, picked after session 2 was seen; its tuning used session 1 only. Person by person no test finds a difference
    from the carried 2 s model.</>);
  if (pick === CARRIED) notes.push(<>One of the two final models (see the <TabLink to="final" /> tab): picked on session-1 validation
    before session 2 was opened; on session 2 it is within 0.01 Nm of the 0.5 s window.</>);
  return (
    <Stack gap="lg" data-testid="study-page">
      <div className="page-heading">
        <Title order={2}>Window length</Title>
        <Text size="sm" c="dimmed">
          Every model learns from session 1 and is tested on session 2. First,
          each length's tuned network on session-1 validation, where the carried 2 s model was picked before session 2 was
          opened. Then the window sweep tests every length (0.5–10 s, reset and carried state) on session 2: the 0.5 s reset
          window came out lowest. Head to head on all 8 people the two are about equal, so both are final models. Below that, pick one setting by its memory and window length to see its
          session-2 results in detail and how to re-run it.
        </Text>
      </div>
      <Help />
      <WindowChoice />
      <SweepSection id={pick} />
      <Title order={3} mt="sm" data-testid="one-setting">One setting in detail</Title>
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
            {notes.map((n, i) => <Note key={i}>{n}</Note>)}
          </Stack>
        )}
      </Stack>
      <AllPeople people={people} m="nmae" from={from} />
      <AllPeople people={people} m="r2" />
      <WorstPositions id={pick} people={people} />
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
        <Accordion.Control><Text fw={600}>Training time</Text></Accordion.Control>
        <Accordion.Panel>
          {open === 'details' && (
            <Stack gap="lg">
              <RunTime id={id} />
            </Stack>
          )}
        </Accordion.Panel>
      </Accordion.Item>
      <Accordion.Item value="weights">
        <Accordion.Control><Text fw={600}>Starting weights per seed</Text></Accordion.Control>
        <Accordion.Panel>{open === 'weights' && <SeedWeights id={id} />}</Accordion.Panel>
      </Accordion.Item>
    </Accordion>
  );
}

/** what each seed of the setting starts from: one fixed set of starting weights per seed and network size */
function SeedWeights({ id }: { id: string }) {
  const s = settingOf(id);
  const net = startingWeights(s.units, s.layers);
  if (!net) return <Text size="sm">This setting is not a network, so it has no starting weights; its seed changes nothing.</Text>;
  const seeds = [...new Set(runsOf(id).flatMap((p) => p.seeds))].sort((a, b) => a - b);
  type R = { seed: number } & SeedStart;
  const rows: R[] = seeds.filter((k) => net.seeds[k]).map((k) => ({ seed: k, ...net.seeds[k] }));
  const vals = (v: number[]) => v.map((x) => x.toFixed(4)).join(', ');
  const cols: Column<R>[] = [
    { key: 'seed', label: 'Seed', render: (r) => r.seed },
    { key: 'sha', label: 'Fingerprint (SHA-256, first 12)', render: (r) => <Code>{r.sha256.slice(0, 12)}</Code> },
    { key: 'in', label: 'First 3 input weights', align: 'right', render: (r) => vals(r.input_first) },
    { key: 'out', label: 'First 3 output weights', align: 'right', render: (r) => vals(r.output_first) },
  ];
  return (
    <Stack gap="sm">
      <Text size="sm">
        A seed fixes one set of starting weights ({net.n_params.toLocaleString('en')} for a {net.units} × {net.layers} network).
        With the same seed, all 6 people and every {net.units} × {net.layers} setting (reset or carried, any window length or
        dropout) start from the same weights; each seed starts from different ones. Input weights are drawn Glorot uniform,
        recurrent weights orthogonal, the output layer Glorot uniform; biases start at 0, the forget gate's at 1.
        The fingerprint is a SHA-256 of all the starting weights, the same as <Code>init_weights_sha256</Code> in a re-run's JSON.
        These values are computed with today's code and the runs' TensorFlow version; the runs themselves did not record them.
      </Text>
      <DataTable columns={cols} rows={rows} rowKey={(r) => String(r.seed)} dense minWidth={620} />
    </Stack>
  );
}

/** how to navigate and read the page */
function Help() {
  return (
    <Accordion variant="contained" data-testid="help">
      <Accordion.Item value="help">
        <Accordion.Control>Info</Accordion.Control>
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
      {nmae && <NmaeSteps n={seedsN(people.map((p) => p.seeds.length))} />}
      <PeopleLines lines={lines} order={order} m={m} label={`${nmae ? 'nMAE' : 'R²'} against ankle position for every person`} />
      {nmae && <Summary people={people} from={from} />}
    </SectionCard>
  );
}

/** how a person's nMAE is computed, step by step */
function NmaeSteps({ n }: { n: string }) {
  const steps = [
    ['Scale', "the 99th percentile of the person's measured active torque (absolute value) on session 2."],
    ['Each position', `the mean absolute error of one run on that trial, from the scoring start, divided by the scale. The chart shows this, median over ${n}.`],
    ['Each run', 'the mean over the person\'s positions.'],
    ['The person', `the median over ${n}. The headline above is the median over people.`],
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
  const n = seedsN(people.map((p) => p.seeds.length));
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
          <Text size="sm" mb="sm">Per person, the median over {n}. Every run is scored from {from.map(secs).join(', ')} s after each trial's start. nMAE (the pre-registered metric):
        the MAE at each position divided by the 99th percentile of the person's measured active torque on session 2, then the mean over positions.
        MAE (Nm): the same without the division. R²: within each position (one trial at one angle); the median of the positions hides the bad ones, so
        the worst position is shown too (per seed the lowest R², then the median over {n}). Peak torque: the largest |measured torque| of the
        predicted target over the scored samples. [ ]: interval for the median over {n} ({levels ? <>covers {levels}; none with 1 seed</> : 'no interval with 1 seed'}); it shows training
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
  // the only run-by-run reproduction check on record is the new subjects' (sine follow-up); it is not about this setting's runs
  const reproduced = 'Runs use 1 thread and a fixed seed, so a re-run on the same code should give the same predictions; this setting\'s runs have not been re-run to check.'
    + (SINE ? ` The new subjects' ${Object.keys(SINE.reproduction.max_abs_diff_nm).length} runs were trained again for the sine follow-up and matched their first predictions within ${SINE.tolerance_nm} Nm (${SINE.reproduction.not_reproduced.length} did not).` : '');
  return (
    <SectionCard testId="study-reproduce" title="How to reproduce this setting"
      description="The commands below re-run this setting from the repository root, on the code its runs were made with; today's code may not give the same predictions.">
      <Stack gap="md">
        <Stack gap={4}>
          <Text size="sm"><b>1. Code and software</b> · the code the runs were made with, which is in the fork {RUNS_REPO} (each run's JSON records which version; check it out in a clone of the fork), and a .venv with the versions these runs used (shown under Processing capabilities). {CODE_REPO} holds today's code only.</Text>
          <Text size="sm"><b>2. Recordings</b> · the .flb files are participant data and are not in git. Point EMG_DATA_DIR at the folder holding them (<Code>export EMG_DATA_DIR=/path/to/recordings</Code>).</Text>
          <Text size="sm"><b>3. Run</b> · the queue skips runs whose results already exist: move the existing results away first to train them again. A run made on uncommitted code is recorded as such, and the analyses then refuse to report anything until it is re-run on committed code. {reproduced}</Text>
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
