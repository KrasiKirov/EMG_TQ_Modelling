import { useState } from 'react';
import { Accordion, Select, Stack, Text, Title } from '@mantine/core';
import { DataTable, Note, SectionCard, type Column } from '../components/common';
import { EChart } from '../components/EChart';
import { seedsOption } from '../charts/replication';
import { REP, REP_SETTINGS, chanceNote, outcomeText, repNetText, repRunsOf, repTimesOf, replicationRows, type ReplicationRow } from '../lib/replication';
import { REP_WAVES } from '../lib/studyWaves';
import { personScore } from '../lib/score';
import { median } from '../lib/stats';
import { fmt } from '../lib/format';
import { pct } from '../lib/windowSweep';
import { useView } from '../state';
import { AllPeople, Cmd, RunTimeCard, WorstPositions } from './StudyTab';
import { CODE_REPO, RUNS_REPO } from '../content/repos';

const f4 = (v: number | null | undefined) => (typeof v === 'number' && Number.isFinite(v) ? v.toFixed(4) : '–');
const range = (r: [number, number]) => `${f4(r[0])} to ${f4(r[1])}`;
const seedText = (s: number[]) => `seeds ${Math.min(...s)}–${Math.max(...s)}`;

/** the new people (KDN, KLL), laid out like the Runs tab: one filter picks the carried model or the 0.5 s window; every section shows
 * that setting; then the carried model against the 0.5 s window (the sine trials are on the Dynamic trials tab) */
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
          the carried model (2 s window), chosen on session-1 validation, and the 0.5 s reset window, picked afterwards because it had the lowest session-2 error in the window sweep.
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

/** the carried model against the 0.5 s window per person: the decision, each seed's score and the change */
function Comparison() {
  const { tokens } = useView();
  const rows = replicationRows();
  const cols: Column<ReplicationRow>[] = [
    { key: 'person', label: 'Person', render: (r) => r.person },
    { key: 'a0', label: 'Carried: median nMAE', align: 'right', render: (r) => f4(r.a0), sort: (r) => r.a0 },
    { key: 'nm', label: 'Carried: median MAE (Nm)', align: 'right', render: (r) => r.a0Nm.toFixed(2), sort: (r) => r.a0Nm },
    { key: 'seeds', label: 'Carried: over seeds', align: 'right', render: (r) => range(r.a0Seeds) },
    { key: 'effect', label: 'Carried vs 0.5 s window', align: 'right', render: (r) => pct(Math.log1p(r.effect / 100)), sort: (r) => r.effect },
    { key: 'range', label: 'Change over seeds', align: 'right', render: (r) => `${pct(r.seedRange[0])} to ${pct(r.seedRange[1])}` },
  ];
  return (
    <SectionCard testId="people-replication" title="The carried model against the 0.5 s window"
      description={`Seeds ${Math.min(...REP.seeds)}–${Math.max(...REP.seeds)}, scored on the samples both predict. Change = the carried model against the 0.5 s window (negative: the carried model has the lower error).`}>
      <Stack gap="sm">
        <Text size="sm" fw={600} data-testid="people-outcome">{outcomeText()}</Text>
        <div>
          <Text size="md" fw={600} mb={4}>Session-2 nMAE per seed</Text>
          <Text size="sm" c="dimmed" mb={4}>Dots: each seed; bar: the median of the 5 seeds.</Text>
          <EChart label="Session-2 nMAE per seed, the carried model and the 0.5 s window, per new person" height={300} option={seedsOption(tokens)} />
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
      description={`The commands below re-run this setting from the repository root, on the code its runs were made with: each run's JSON records which version, and that code is in the fork ${RUNS_REPO} (${CODE_REPO} holds today's code only).`}>
      <Stack gap="md">
        <Text size="sm">The recordings are not in git: point EMG_DATA_DIR at the folder holding them. The queue skips runs whose results already exist, so move the existing results away first.</Text>
        <Cmd label="Every run of this setting" cmd={`.venv/bin/python -m EXPERIMENTS.pipeline.run_queue --exps ${spec} --subjects ${subjects} --seeds ${seeds} --workers 6`} />
        <Cmd label="One run (one person, one seed)" cmd={`.venv/bin/python -m EXPERIMENTS.pipeline.run --exp ${spec} --subject ${REP.people[0]} --seed ${REP.seeds[0]}`} />
        <Cmd label="Then update this page (back on main)" cmd="git checkout main && .venv/bin/python -m EXPERIMENTS.analysis.build_dashboard" />
      </Stack>
    </SectionCard>
  );
}
