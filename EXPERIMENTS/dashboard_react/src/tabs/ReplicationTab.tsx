import { useState } from 'react';
import { Accordion, Select, SimpleGrid, Stack, Text, Title } from '@mantine/core';
import { DataTable, Note, SectionCard, type Column } from '../components/common';
import { EChart } from '../components/EChart';
import { seedsOption, sineAngleOption } from '../charts/replication';
import { waveOption, type WaveLine } from '../charts/options';
import { REP, REP_SETTINGS, chanceNote, outcomeText, repNetText, repRunsOf, repTimesOf, replicationRows, type ReplicationRow } from '../lib/replication';
import { SINE, SINE_WAVES, type SineData } from '../lib/sine';
import { REP_WAVES, WAVE_SPAN } from '../lib/studyWaves';
import { personScore } from '../lib/score';
import { median } from '../lib/stats';
import { fmt } from '../lib/format';
import { pct } from '../lib/windowSweep';
import { useView } from '../state';
import { AllPeople, Cmd, RunTimeCard, WorstPositions } from './StudyTab';

const f4 = (v: number | null | undefined) => (typeof v === 'number' && Number.isFinite(v) ? v.toFixed(4) : '–');
const range = (r: [number, number]) => `${f4(r[0])} to ${f4(r[1])}`;
const seedText = (s: number[]) => `seeds ${Math.min(...s)}–${Math.max(...s)}`;

/** the new people (KDN, KLL), laid out like the Runs tab: one filter picks A0 or the 0.5 s window; every section shows
 * that setting; then A0 against the 0.5 s window, and the sine follow-up once sine.json exists */
export function ReplicationTab() {
  const [spec, setSpec] = useState(REP_SETTINGS[0].spec);
  const cur = REP_SETTINGS.find((s) => s.spec === spec)!;
  const people = repRunsOf(spec);
  const from = [...new Set(Object.values(REP.page.score_from[spec] ?? {}))].sort((a, b) => a - b);
  return (
    <Stack gap="lg" data-testid="people-page">
      <div className="page-heading">
        <Title order={2}>New people</Title>
        <Text size="sm" c="dimmed" data-testid="people-heading">
          {REP.people.length} new people ({REP.people.join(', ')}) ran two models, each trained on the person's session 1 and tested on session 2:
          A0, chosen on session-1 validation, and the 0.5 s reset window, picked afterwards because it had the lowest session-2 error in the window sweep.
          MDR and MM had no EMG, and OH had no passive values.
        </Text>
      </div>
      <div className="filters" data-testid="people-filters">
        <Select label="Setting" aria-label="Setting" w={300} value={spec} allowDeselect={false}
          data={REP_SETTINGS.map((x) => ({ value: x.spec, label: x.title }))} onChange={(v) => v && setSpec(v)} />
        <Text size="sm" mt={6} data-testid="people-setting">
          Showing: <b>{cur.title}</b>{repNetText(spec) && ` · ${repNetText(spec)}`} · {people.length} people · {seedText(REP.seeds)} per person
          {' '}· median session-2 error <b>{fmt(median(people.map((p) => personScore(p, 'nmae'))), 3)} nMAE</b> ({fmt(median(people.map((p) => personScore(p, 'mae'))), 2)} Nm)
        </Text>
      </div>
      <Text size="xs" c="dimmed" mt={-8}>Target: active torque, the measured torque minus the passive torque at each sample's angle. No relaxed holds were recorded: the passive torque comes from the relaxed torque noted at each position (metadata file), one table for both sessions.</Text>
      <AllPeople people={people} m="nmae" from={from} order={REP.people} />
      <AllPeople people={people} m="r2" order={REP.people} />
      <WorstPositions id={spec} people={people} waves={REP_WAVES} target="active torque (Nm)" />
      <Comparison />
      {SINE && <SineSection sine={SINE} spec={spec} title={cur.title} />}
      <Reproduce spec={spec} />
      <Accordion variant="contained" data-testid="people-details">
        <Accordion.Item value="details">
          <Accordion.Control><Text fw={600}>Training time</Text></Accordion.Control>
          <Accordion.Panel><RunTimeCard people={repTimesOf(spec)} /></Accordion.Panel>
        </Accordion.Item>
      </Accordion>
    </Stack>
  );
}

/** A0 against the 0.5 s window per person: the decision, each seed's score and the change */
function Comparison() {
  const { tokens } = useView();
  const rows = replicationRows();
  const cols: Column<ReplicationRow>[] = [
    { key: 'person', label: 'Person', render: (r) => r.person },
    { key: 'a0', label: 'A0 median nMAE', align: 'right', render: (r) => f4(r.a0), sort: (r) => r.a0 },
    { key: 'nm', label: 'A0 median MAE (Nm)', align: 'right', render: (r) => r.a0Nm.toFixed(2), sort: (r) => r.a0Nm },
    { key: 'seeds', label: 'A0 over seeds', align: 'right', render: (r) => range(r.a0Seeds) },
    { key: 'effect', label: 'A0 vs 0.5 s window', align: 'right', render: (r) => pct(Math.log1p(r.effect / 100)), sort: (r) => r.effect },
    { key: 'range', label: 'Change over seeds', align: 'right', render: (r) => `${pct(r.seedRange[0])} to ${pct(r.seedRange[1])}` },
  ];
  return (
    <SectionCard testId="people-replication" title="A0 against the 0.5 s window"
      description={`Seeds ${Math.min(...REP.seeds)}–${Math.max(...REP.seeds)}, scored on the samples both predict. Change = A0 against the 0.5 s window (negative: A0 has the lower error).`}>
      <Stack gap="sm">
        <Text size="sm" fw={600} data-testid="people-outcome">{outcomeText()}</Text>
        <div>
          <Text size="md" fw={600} mb={4}>Session-2 nMAE per seed</Text>
          <Text size="sm" c="dimmed" mb={4}>Dots: each seed; bar: the median of the 5 seeds.</Text>
          <EChart label="Session-2 nMAE per seed, A0 and the 0.5 s window, per new person" height={300} option={seedsOption(tokens)} />
        </div>
        <DataTable columns={cols} rows={rows} rowKey={(r) => r.person} rowTestId={(r) => `people-row-${r.person}`} dense minWidth={820} />
        <Note>{chanceNote(REP.people.length)}</Note>
      </Stack>
    </SectionCard>
  );
}

/** the commands that re-run this replication setting */
function Reproduce({ spec }: { spec: string }) {
  const subjects = REP.people.join(' ');
  const seeds = REP.seeds.join(' ');
  return (
    <SectionCard testId="people-reproduce" title="How to reproduce this setting"
      description={`Runs of this setting were made on commit(s) ${(REP.page.commits[spec] ?? []).join(', ')} (spec EXPERIMENTS/configs/${spec}.json), pre-registered in EXPERIMENTS/protocol/replication.json. Between these commits the training code did not change. The commands below are for those commits (git checkout ${(REP.page.commits[spec] ?? ['main'])[0]}), run from the repository root.`}>
      <Stack gap="md">
        <Text size="sm">The recordings are not in git: point EMG_DATA_DIR at the folder holding them. Runs write to EXPERIMENTS/results_rep/{spec}; the queue skips runs whose results already exist and has no --force option at these commits, so move the existing results away first.</Text>
        <Cmd label="Every run of this setting" cmd={`.venv/bin/python -m EXPERIMENTS.pipeline.run_queue --exps ${spec} --subjects ${subjects} --seeds ${seeds} --workers 6`} />
        <Cmd label="One run (one person, one seed)" cmd={`.venv/bin/python -m EXPERIMENTS.pipeline.run --exp ${spec} --subject ${REP.people[0]} --seed ${REP.seeds[0]}`} />
        <Cmd label="Then update this page (back on main)" cmd="git checkout main && .venv/bin/python -m EXPERIMENTS.analysis.build_dashboard" />
      </Stack>
    </SectionCard>
  );
}

const ARM_NAME: Record<string, string> = { A0: 'A0', w50: '0.5 s window' };

interface SineRow { arm: string; person: string; nmae: number | null | undefined; rising?: number; falling?: number }
interface SineRun { arm: string; person: string; seed: number; mae2?: number; nmae2?: number; nmae1?: number; fixed?: number; diff?: number }

/** every sine run: its session-2 and session-1 sine scores, the same run's fixed-angle session-2 nMAE and how closely
 * the retrained run reproduced its original replication run */
function sineRuns(sine: SineData): SineRun[] {
  const c = REP.comparison;
  return sine.arms.flatMap((arm) => sine.people.flatMap((person) => sine.seeds.map((seed) => {
    const per = sine.sine[arm]?.[person], sc = sine.scale[person];
    const mae2 = per?.S2?.mae_nm[seed], mae1 = per?.S1?.mae_nm[seed];
    const fixed = (arm === 'A0' ? c.per_person : c.comparator_per_person)[person]?.[seed];
    return { arm, person, seed, mae2, nmae2: mae2 !== undefined ? mae2 / sc : undefined, nmae1: mae1 !== undefined ? mae1 / sc : undefined,
      fixed, diff: sine.reproduction.max_abs_diff_nm[`${arm} ${person} ${seed}`] };
  })));
}

/** the sine follow-up: summary per arm and person, curves for the chosen model, every run, error by angle */
function SineSection({ sine, spec, title }: { sine: SineData; spec: string; title: string }) {
  const { tokens } = useView();
  const rows: SineRow[] = sine.arms.flatMap((arm) => sine.people.map((person) => ({
    arm, person, nmae: sine.sine[arm]?.[person]?.S2?.median_nmae, ...sine.by_direction[arm]?.[person],
  })));
  const total = Object.keys(sine.reproduction.max_abs_diff_nm).length;
  const bad = sine.reproduction.not_reproduced.length;
  const cols: Column<SineRow>[] = [
    { key: 'arm', label: 'Model', render: (r) => ARM_NAME[r.arm] ?? r.arm },
    { key: 'person', label: 'Person', render: (r) => r.person },
    { key: 'nmae', label: 'Median sine nMAE', align: 'right', render: (r) => f4(r.nmae), sort: (r) => r.nmae ?? NaN },
    { key: 'rising', label: 'Rising', align: 'right', render: (r) => f4(r.rising), sort: (r) => r.rising ?? NaN },
    { key: 'falling', label: 'Falling', align: 'right', render: (r) => f4(r.falling), sort: (r) => r.falling ?? NaN },
  ];
  const runCols: Column<SineRun>[] = [
    { key: 'arm', label: 'Model', render: (r) => ARM_NAME[r.arm] ?? r.arm },
    { key: 'person', label: 'Person', render: (r) => r.person },
    { key: 'seed', label: 'Seed', align: 'right', render: (r) => r.seed, sort: (r) => r.seed },
    { key: 'mae2', label: 'Sine MAE (Nm)', align: 'right', render: (r) => fmt(r.mae2, 2), sort: (r) => r.mae2 ?? NaN },
    { key: 'nmae2', label: 'Sine nMAE', align: 'right', render: (r) => f4(r.nmae2), sort: (r) => r.nmae2 ?? NaN },
    { key: 'nmae1', label: 'Sine nMAE, session 1', align: 'right', render: (r) => f4(r.nmae1), sort: (r) => r.nmae1 ?? NaN },
    { key: 'fixed', label: 'Fixed-angle nMAE', align: 'right', render: (r) => f4(r.fixed), sort: (r) => r.fixed ?? NaN },
    { key: 'diff', label: 'Retrained vs original (Nm)', align: 'right',
      render: (r) => (r.diff === undefined ? '–' : r.diff === 0 ? '0' : r.diff.toExponential(1)), sort: (r) => r.diff ?? NaN },
  ];
  const wavesFor = (p: string) => {
    const w = SINE_WAVES?.curves(spec, p, 0), b = SINE_WAVES?.positions(spec, p)[0];
    return w && b ? { w, b } : null;
  };
  const people = sine.people.filter((p) => wavesFor(p));
  return (
    <SectionCard testId="people-sine" title="Sine movement"
      description={`The same models predicting each person's 0.1 Hz sine-movement trials, which they never saw in training. Session 2 unless marked; scored from ${secs1(sine)} s into each trial. ${total - bad} of ${total} replication runs reproduced their first predictions to within ${sine.tolerance_nm} Nm when trained again.`}>
      <Stack gap="lg">
        <DataTable columns={cols} rows={rows} rowKey={(r) => `${r.arm} ${r.person}`} dense minWidth={640} />
        {people.length > 0 && (
          <Stack gap="xs">
            <Text fw={600}>Measured and predicted torque: {title}</Text>
            <Text size="sm" c="dimmed">The session-2 sine trial of each person, with the best and the worst seed (lowest and highest sine MAE). Pick the other model in Setting above to see its runs.</Text>
            <SimpleGrid cols={{ base: 1, lg: 2 }} spacing="md">
              {people.map((p) => {
                const { w, b } = wavesFor(p)!;
                const lines: WaveLine[] = [
                  { name: 'measured', color: tokens.ink, width: 1.8, data: w.measured.v, time: w.measured.t },
                  { name: `best · seed ${b.best.seed}`, color: tokens.a, width: 1.4, data: w.best.v, time: w.best.t },
                  { name: `worst · seed ${b.worst.seed}`, color: tokens.b, width: 1.4, data: w.worst.v, time: w.worst.t },
                ];
                return (
                  <div key={p}>
                    <Text size="sm" fw={600}>{p} · median R² {fmt(b.median_r2)}</Text>
                    <Text size="xs" c="dimmed" className="num" mb={4}>
                      Best: R² {fmt(b.best.r2)}, MAE {fmt(b.best.mae)} Nm · Worst: R² {fmt(b.worst.r2)}, MAE {fmt(b.worst.mae)} Nm
                    </Text>
                    <EChart label={`${p}: measured torque on the sine trial and the best and worst run of ${title}`} height={300}
                      option={waveOption(WAVE_SPAN, lines, tokens, false, 'active torque (Nm)')} />
                  </div>
                );
              })}
            </SimpleGrid>
          </Stack>
        )}
        <Stack gap="xs">
          <Text fw={600}>Every sine run</Text>
          <Text size="sm" c="dimmed">One row per run. Fixed-angle nMAE is the same run on the session-2 fixed-angle trials, scored as in the comparison above. The last column is the largest difference between the run's session-2 predictions, trained again for this follow-up, and its original replication run (0 = identical).</Text>
          <DataTable columns={runCols} rows={sineRuns(sine)} rowKey={(r) => `${r.arm} ${r.person} ${r.seed}`} dense minWidth={960} />
        </Stack>
        <Stack gap="xs">
          <Text fw={600}>Error by angle</Text>
          <Text size="sm" c="dimmed">Session-2 sine nMAE in angle bins around the person's fixed angles (edges halfway between them), median over seeds.</Text>
          <SimpleGrid cols={{ base: 1, lg: 2 }} spacing="md">
            {sine.people.map((p) => (
              <div key={p}>
                <Text size="sm" fw={600}>{p}</Text>
                <EChart label={`${p}: session-2 sine nMAE by angle, A0 and the 0.5 s window`} height={300} option={sineAngleOption(tokens, sine, p)} />
              </div>
            ))}
          </SimpleGrid>
        </Stack>
        <Note>The passive torque during movement comes from the fixed-angle table.</Note>
      </Stack>
    </SectionCard>
  );
}

/** the latest scoring start (s) of any arm and person on session 2 */
const secs1 = (sine: SineData) => Math.max(...sine.arms.flatMap((a) => sine.people.map((p) => sine.sine[a]?.[p]?.S2?.from_s ?? 0)));
