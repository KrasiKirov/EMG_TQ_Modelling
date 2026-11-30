import { useState } from 'react';
import { Select, SimpleGrid, Stack, Text, Title } from '@mantine/core';
import { DataTable, Note, SectionCard, type Column } from '../components/common';
import { EChart } from '../components/EChart';
import { sineAngleOption } from '../charts/replication';
import { waveOption, type WaveLine } from '../charts/options';
import { REP, REP_SETTINGS } from '../lib/replication';
import { SINE, SINE_WAVES, type SineData } from '../lib/sine';
import { WAVE_SPAN } from '../lib/studyWaves';
import { fmt } from '../lib/format';
import { useView } from '../state';

const f4 = (v: number | null | undefined) => (typeof v === 'number' && Number.isFinite(v) ? v.toFixed(4) : '–');

/** the new people's sine-movement trials: one filter picks the model whose measured and predicted curves are shown */
export function DynamicTab() {
  const [spec, setSpec] = useState(REP_SETTINGS[0].spec);
  const cur = REP_SETTINGS.find((s) => s.spec === spec)!;
  return (
    <Stack gap="lg" data-testid="dynamic-page">
      <div className="page-heading">
        <Title order={2}>Dynamic trials</Title>
        <Text size="sm" c="dimmed">
          The new people's two models ({REP_SETTINGS.map((x) => x.title).join(' and ')}) predicting trials where the ankle moved in a slow sine, which they never saw in training.
        </Text>
      </div>
      <div className="filters" data-testid="dynamic-filters">
        <Select label="Setting" aria-label="Setting" w={300} value={spec} allowDeselect={false}
          data={REP_SETTINGS.map((x) => ({ value: x.spec, label: x.title }))} onChange={(v) => v && setSpec(v)} />
      </div>
      {SINE ? <SineSection sine={SINE} spec={spec} title={cur.title} /> : <Text size="sm" c="dimmed">No sine results yet.</Text>}
    </Stack>
  );
}

const ARM_NAME: Record<string, string> = { A0: 'carried, 2 s window', w50: '0.5 s window' };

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
      description={`Each person's 0.1 Hz sine-movement trials. Session 2 unless marked; scored from ${secs1(sine)} s into each trial. ${total - bad} of ${total} replication runs reproduced their first predictions to within ${sine.tolerance_nm} Nm when trained again.`}>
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
          <Text size="sm" c="dimmed">One row per run. Fixed-angle nMAE is the same run on the session-2 fixed-angle trials, scored as in the New people tab's comparison. The last column is the largest difference between the run's session-2 predictions, trained again for this follow-up, and its original replication run.</Text>
          <DataTable columns={runCols} rows={sineRuns(sine)} rowKey={(r) => `${r.arm} ${r.person} ${r.seed}`} dense minWidth={960} />
        </Stack>
        <Stack gap="xs">
          <Text fw={600}>Error by angle</Text>
          <Text size="sm" c="dimmed">Session-2 sine nMAE in angle bins around the person's fixed angles (edges halfway between them), median over seeds.</Text>
          <SimpleGrid cols={{ base: 1, lg: 2 }} spacing="md">
            {sine.people.map((p) => (
              <div key={p}>
                <Text size="sm" fw={600}>{p}</Text>
                <EChart label={`${p}: session-2 sine nMAE by angle, the carried model and the 0.5 s window`} height={300} option={sineAngleOption(tokens, sine, p)} />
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
