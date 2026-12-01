import { useState } from 'react';
import { Accordion, Code, Select, Stack, Text, Title } from '@mantine/core';
import { TabLink } from '../components/TabLink';
import { DataTable, SectionCard, type Column } from '../components/common';
import { REP, REP_SETTINGS, repNetText, repRunsOf, repTimesOf, replicationRows, type ReplicationRow } from '../lib/replication';
import { personScore } from '../lib/score';
import { median } from '../lib/stats';
import { fmt } from '../lib/format';
import { AllPeople, Cmd, RunTimeCard } from './StudyTab';
import { SineSection } from './Sine';
import { SINE } from '../lib/sine';

const f4 = (v: number | null | undefined) => (typeof v === 'number' && Number.isFinite(v) ? v.toFixed(4) : '–');
const seedText = (s: number[]) => `${s.length} seeds (${Math.min(...s)}–${Math.max(...s)})`;

/** the new people (KDN, KLL), laid out like the Runs tab: one filter picks the carried model or the 0.5 s window; every section shows
 * that setting; then the 0.5 s window against the carried model, and the dynamic (sine) trials */
export function ReplicationTab() {
  const [spec, setSpec] = useState(REP_SETTINGS[0].spec);
  const cur = REP_SETTINGS.find((s) => s.spec === spec)!;
  const people = repRunsOf(spec);
  const from = [...new Set(Object.values(REP.page.score_from[spec] ?? {}))].sort((a, b) => a - b);
  return (
    <Stack gap="lg">
      <div className="page-heading">
        <Title order={2}>New subjects</Title>
        <Text size="sm" c="dimmed">
          The 0.5 s reset window and the carried 2 s model on {REP.people.length} new subjects ({REP.people.join(', ')}), each trained
          on the subject's session 1 and tested on session 2: first on isometric trials, then on dynamic
          trials. Pick the model with the Setting filter. MDR and MM (no EMG) and OH (no
          passive values) were left out. Measured and predicted torque at every position is on the <TabLink to="raw" /> tab.
        </Text>
      </div>
      <Comparison />
      <div className="filters">
        <Select label="Setting" aria-label="Setting" w={300} value={spec} allowDeselect={false}
          data={REP_SETTINGS.map((x) => ({ value: x.spec, label: x.title }))} onChange={(v) => v && setSpec(v)} />
        <Text size="sm" mt={6}>
          Showing: <b>{cur.title}</b>{repNetText(spec) && ` · ${repNetText(spec)}`} · {people.length} subjects · {seedText(REP.seeds)} per subject
          {' '}· median session-2 error <b>{fmt(median(people.map((p) => personScore(p, 'nmae'))), 3)} nMAE</b> ({fmt(median(people.map((p) => personScore(p, 'mae'))), 2)} Nm)
        </Text>
      </div>
      <AllPeople people={people} m="nmae" from={from} order={REP.people} />
      <AllPeople people={people} m="r2" order={REP.people} />
      {SINE ? <SineSection sine={SINE} spec={spec} title={cur.title} /> : <Text size="sm" c="dimmed">No sine results yet.</Text>}
      <Reproduce spec={spec} />
      <Accordion variant="contained">
        <Accordion.Item value="details">
          <Accordion.Control><Text fw={600}>Training time</Text></Accordion.Control>
          <Accordion.Panel><RunTimeCard people={repTimesOf(spec)} /></Accordion.Panel>
        </Accordion.Item>
      </Accordion>
    </Stack>
  );
}

/** the 0.5 s reset window and the carried model side by side, subject by subject: the medians over seeds */
function Comparison() {
  const rows = replicationRows();
  const both = (v: number, nm: number) => `${f4(v)} (${nm.toFixed(2)} Nm)`;
  const cols: Column<ReplicationRow>[] = [
    { key: 'person', label: 'Subject', render: (r) => r.person },
    { key: 'reset', label: '0.5 s reset window, nMAE', align: 'right', render: (r) => both(r.reset, r.resetNm), sort: (r) => r.reset },
    { key: 'carried', label: 'Carried 2 s model, nMAE', align: 'right', render: (r) => both(r.carried, r.carriedNm), sort: (r) => r.carried },
  ];
  return (
    <SectionCard title="The 0.5 s reset window against the carried model">
      <Stack gap="sm">
        <DataTable columns={cols} rows={rows} rowKey={(r) => r.person} dense minWidth={620} />
      </Stack>
    </SectionCard>
  );
}

/** the commands that re-run this replication setting */
function Reproduce({ spec }: { spec: string }) {
  const subjects = REP.people.join(' ');
  const seeds = REP.seeds.join(' ');
  return (
    <SectionCard title="How to reproduce this setting"
      description="Run the commands below from the repository root.">
      <Stack gap="md">
        <Text size="sm">Activate a Python environment with the package versions listed under Processing capabilities. The .flb recordings go in <Code>data/subjects/</Code> at the repository root.</Text>
        <Cmd label="Every run of this setting" cmd={`python -m EXPERIMENTS.pipeline.run_queue --exps ${spec} --subjects ${subjects} --seeds ${seeds} --workers 6`} />
        <Cmd label="One run (one subject, one seed)" cmd={`python -m EXPERIMENTS.pipeline.run --exp ${spec} --subject ${REP.people[0]} --seed ${REP.seeds[0]}`} />
        <Text size="sm">Each run is written to <Code>EXPERIMENTS/runs/{spec}/&lt;subject&gt;/</Code> on your computer; this page does not change. To compare with the numbers on this page, score the runs:</Text>
        <Cmd label="Score the runs" cmd={`python -m EXPERIMENTS.analysis.score_spec ${spec}`} />
      </Stack>
    </SectionCard>
  );
}
