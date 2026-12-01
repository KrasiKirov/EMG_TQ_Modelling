import { useEffect, useMemo, useState, type ReactNode } from 'react';
import { TabLink } from '../components/TabLink';
import { Accordion, Button, Code, CopyButton, Group, Select, SimpleGrid, Stack, Text, Title } from '@mantine/core';
import { EChart } from '../components/EChart';
import { DataTable, Note, SectionCard, type Column } from '../components/common';
import { runtimeOption } from '../charts/study';
import { PeopleLines } from '../components/PeopleLines';
import { choiceOf, DEFAULT, entry, PARAMS, pickable, pickFor, runsOf, scoreFrom, settingOf, timesOf, optionsOf,
  type PersonRuns } from '../lib/v2';
import { personScore, scoreCI, worstR2 } from '../lib/score';
import { ciLevelText, type MedianCI } from '../lib/boxstats';
import { median } from '../lib/stats';
import { useView } from '../state';
import { waveOption, type WaveLine } from '../charts/options';
import { STUDY_WAVES, WAVE_SPAN, type Waves } from '../lib/studyWaves';
import { fmt, posLabel, secs, seedsN } from '../lib/format';
import { HELP_SECTIONS } from '../content/help';
import { SweepSection } from './Sweep';
import { WindowChoice } from '../components/WindowChoice';
import { MODELS } from '../lib/tuning';

const f1 = (v: number) => (Number.isFinite(v) ? v.toFixed(1) : '–');
const plural = (n: number, w: string) => `${n} ${w}${n === 1 ? '' : 's'}`;
/** "median [lo, hi]"; no interval for a single seed */
const withCI = (v: number, c: MedianCI | null, d: number) => (Number.isFinite(v) ? v.toFixed(d) : '–') + (c && Number.isFinite(c.lo) ? ` [${c.lo.toFixed(d)}, ${c.hi.toFixed(d)}]` : '');
const seedRange = (s: number[]) => (s.length === 1 ? `1 seed (${s[0]})` : `${s.length} seeds (${Math.min(...s)}–${Math.max(...s)})`);

/** the two models kept: the 0.5 s reset window (lowest session-2 median; the tab opens on it) and the carried 2 s model (A0, the session-1 pick) */
const RESET = MODELS.reset.setting;
const CARRIED = DEFAULT;
const OPENS_ON = RESET;

/** the setting in the address bar (#setting=<id>); anything else (an old link, a typo) opens the 0.5 s reset window */
function settingFromHash(): string {
  const id = new URLSearchParams(window.location.hash.replace(/^#/, '')).get('setting');
  return id && pickable(id) ? id : OPENS_ON;
}

/** One template: the filters choose a main-study setting; every section below shows that setting. */
export function StudyTab() {
  const [pick, setPickRaw] = useState<string>(settingFromHash);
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
    };
    window.addEventListener('hashchange', onHash);
    return () => window.removeEventListener('hashchange', onHash);
  }, []);
  const choose = (key: string, value: string) => setPickRaw(pickFor(pick, key, value));
  const e = entry(pick);
  const st = settingOf(pick);
  const people = useMemo(() => runsOf(pick), [pick]);
  const seeds = [...new Set(people.flatMap((p) => p.seeds))].sort((a, b) => a - b);
  const notes: ReactNode[] = [];
  if (seeds.length === 1) notes.push(`One run per subject (${seedRange(seeds)}): no interval can be given, and the run shown is the only run.`);
  const from = scoreFrom(pick);
  if (from.some((v) => v > 1.0)) notes.push(`Scored from ${from.map(secs).join(', ')} s into each trial, where this window makes its first prediction (other settings from 1 s), so its numbers cover fewer samples per trial.`);
  if (st.kind === 'sweep') notes.push(`${choiceOf(pick).fixed ?? ''} Seeds 10–14 (window sweep, run after the main study).`);
  return (
    <Stack gap="lg">
      <div className="page-heading">
        <Title order={2}>Window length</Title>
        <Text size="sm" c="dimmed">
          Every model trains on the first 80 % of each session-1 trial; the rest of the trial is its validation part. First,
          each window length's tuned network is compared on that session-1 validation part, before session 2 was opened.
          Then the window sweep tests every length (reset 0.2–10 s, carried 0.5–10 s) on session 2. In the sweep all reset
          window lengths use the 0.5 s reset window's hyperparameters, and all carried window lengths use the carried 2 s model's.
        </Text>
      </div>
      <Help />
      <WindowChoice />
      <SweepSection />
      <Title order={3} mt="sm">One setting in detail</Title>
      <div className="filters">
        <Group gap="md" wrap="wrap" align="end">
          {PARAMS.map((x) => (
            <Select key={x.key} label={x.label} aria-label={x.label} w={170} value={e.params[x.key]} allowDeselect={false}
              data={optionsOf(pick, x.key)} onChange={(v) => v && choose(x.key, v)} />
          ))}
        </Group>
        <Text size="sm" mt={6}>
          Showing: <b>{e.title}</b>{st.units ? ` · ${st.units} units × ${plural(st.layers ?? 0, 'layer')}` : ''} · {people.length} subjects · {seedRange(seeds)} per subject
          {' '}· median session-2 error <b>{fmt(median(people.map((p) => personScore(p, 'nmae'))), 3)} nMAE</b> ({fmt(median(people.map((p) => personScore(p, 'mae'))), 2)} Nm)
        </Text>
      </div>
      <Stack gap={4} mt={-8}>
        {notes.length > 0 && (
          <Stack gap={4}>
            {notes.map((n, i) => <Note key={i}>{n}</Note>)}
          </Stack>
        )}
      </Stack>
      <AllPeople people={people} m="nmae" from={from} />
      <AllPeople people={people} m="r2" />
      <WorstPositions id={pick} people={people} />
      <Reproduce id={pick} people={people} />
      <Details id={pick} />
      <BothModels />
    </Stack>
  );
}

/** the closing note: why both the 0.5 s reset window and the carried 2 s model are kept */
function BothModels() {
  const winners = choiceOf(DEFAULT).cellWinners ?? [];
  const s1 = (cell: string) => winners.find((r) => r.cell === cell)?.score ?? NaN;
  const s2 = (id: string) => median(runsOf(id).map((p) => personScore(p, 'nmae')));
  const carriedCell = winners.find((r) => r.chosen)?.cell ?? '';
  return (
    <SectionCard title="Two models kept" style={{ borderLeft: '4px solid var(--accent)' }}>
      <Text size="md">
        On session-1 validation the carried 2 s model had the lowest error of every window length
        (<b>{fmt(s1(carriedCell), 4)} nMAE</b>; the 0.5 s reset window {fmt(s1(MODELS.reset.cell), 4)}). On session 2 the 0.5 s reset
        window had the lowest median error in the window sweep (<b>{fmt(s2(RESET), 3)} nMAE</b> against {fmt(s2(CARRIED), 3)} for the
        carried model). So both are kept and evaluated on the <TabLink to="people" /> and <TabLink to="raw" /> tabs.
      </Text>
    </SectionCard>
  );
}

/** setup details, collapsed: mounted only when open, so the charts inside get their real width */
function Details({ id }: { id: string }) {
  const [open, setOpen] = useState<string | null>(null);
  return (
    <Accordion variant="contained" value={open} onChange={setOpen}>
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
    </Accordion>
  );
}

/** how to navigate and read the page */
function Help() {
  return (
    <Accordion variant="contained">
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
    <SectionCard title={nmae ? 'nMAE by position, all subjects (session 2)' : 'R² by position, all subjects (session 2)'}>
      {nmae && <NmaeSteps />}
      <PeopleLines lines={lines} order={order} m={m} label={`${nmae ? 'nMAE' : 'R²'} against ankle position for every subject`} />
      {nmae && <Summary people={people} from={from} />}
    </SectionCard>
  );
}

/** how a subject's nMAE is made from the runs (the scale is defined in the Info panel) */
function NmaeSteps() {
  return (
    <Text size="sm" c="dimmed" mb="sm">
      A subject's single nMAE: each run (one trained model, one seed) gets one score, the mean of its errors at all positions; the subject's
      nMAE is the median of those scores.
    </Text>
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
    { key: 'subj', label: 'Subject', render: (r) => (r.subj === 'Median' ? <b>{r.subj}</b> : r.subj) },
    { key: 'nmae', label: 'nMAE', align: 'right', render: (r) => withCI(r.nmae, r.nmaeCI, 3) },
    { key: 'mae', label: 'MAE (Nm)', align: 'right', render: (r) => withCI(r.mae, r.maeCI, 2) },
    { key: 'r2', label: 'R², median of positions', align: 'right', render: (r) => withCI(r.r2, r.r2CI, 2) },
    { key: 'worst', label: 'R², worst position', align: 'right', render: (r) => fmt(r.worst) },
    { key: 'peak', label: 'Peak torque (Nm)', align: 'right', render: (r) => f1(r.peak) },
  ];
  return (
    <Accordion variant="contained" mt="md">
      <Accordion.Item value="table">
        <Accordion.Control><Text fw={600} size="sm">The numbers per subject (table)</Text></Accordion.Control>
        <Accordion.Panel>
          <Text size="sm" mb="sm">Each value is the subject's median over {n}, scored from {from.map(secs).join(', ')} s into each trial.
            nMAE as above. R² is per position. [ ]: interval for the median over {n}
            {levels ? <> (covers {levels.includes(',') ? levels : levels.replace(/ with \d+ seeds$/, '')})</> : ' (none with 1 seed)'}.</Text>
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
  const queue = (exp: string, sd: number[]) => `python -m EXPERIMENTS.pipeline.run_queue --exps ${exp} --subjects ${subjects.join(' ')} --seeds ${sd.join(' ')} --workers 6`;
  const one = `python -m EXPERIMENTS.pipeline.run --exp ${id} --subject ${subjects[0] ?? 'JM'} --seed ${own[0] ?? 10}`;
  const score = (exp: string) => `python -m EXPERIMENTS.analysis.score_spec ${exp}`;
  return (
    <SectionCard title="How to reproduce this setting" description="Run the commands below from the repository root.">
      <Stack gap="md">
        <Text size="sm">Activate a Python environment with the package versions listed under Processing capabilities. The .flb recordings go in <Code>data/subjects/</Code> at the repository root.</Text>
        {shared.length > 0 && cell && <Cmd label={`Seeds ${shared.join(', ')} (the runs of FE_cell_${cell}, the same configuration)`} cmd={queue(`FE_cell_${cell}`, shared)} />}
        <Cmd label={shared.length ? `Seeds ${own.join(', ')}` : 'Every run of this setting'} cmd={queue(id, own)} />
        <Cmd label="One run (one subject, one seed)" cmd={one} />
        <Text size="sm">Each run is written to <Code>EXPERIMENTS/runs/&lt;setting&gt;/&lt;subject&gt;/</Code> on your computer; this page does not change. To compare with the numbers on this page, score the runs:</Text>
        {shared.length > 0 && cell && <Cmd label={`Score seeds ${shared.join(', ')}`} cmd={score(`FE_cell_${cell}`)} />}
        <Cmd label={shared.length ? `Score seeds ${own.join(', ')}` : 'Score the runs'} cmd={score(id)} />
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
    <SectionCard title="Measured and predicted torque at the worst positions"
      description="For each subject, the 2 positions with the lowest median R², with the best and worst seed at each.">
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
    <SectionCard title="Training time per run (min)">
      {people.length
        ? <EChart label="Training time per run, every seed per subject" height={320} option={runtimeOption(people, tokens)} />
        : <Text size="sm" c="dimmed">No training times were saved for this experiment.</Text>}
    </SectionCard>
  );
}
