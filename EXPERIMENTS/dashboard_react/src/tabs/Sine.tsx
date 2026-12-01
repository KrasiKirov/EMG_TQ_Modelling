import { SimpleGrid, Stack, Text } from '@mantine/core';
import { DataTable, Note, SectionCard, type Column } from '../components/common';
import { EChart } from '../components/EChart';
import { waveOption, type WaveLine } from '../charts/options';
import { SINE_WAVES, type SineData } from '../lib/sine';
import { WAVE_SPAN } from '../lib/studyWaves';
import { fmt, seedsN } from '../lib/format';
import { useView } from '../state';

const f3 = (v: number | null | undefined) => (typeof v === 'number' && Number.isFinite(v) ? v.toFixed(3) : '–');
const range = (xs: number[], f: (v: number) => string) => `${f(Math.min(...xs))}–${f(Math.max(...xs))}`;

const ARM_NAME: Record<string, string> = { A0: 'carried 2 s model', w50: '0.5 s reset window' };
/** the reset window first, as everywhere on the page */
const ARM_ORDER = ['w50', 'A0'];

interface SineRow { arm: string; person: string; sine?: number | null; fixed?: number; ratio?: number }

/** the new subjects' dynamic trials (on the New subjects tab): sine against fixed-angle error per model and subject, curves
 * for the picked model */
export function SineSection({ sine, spec, title }: { sine: SineData; spec: string; title: string }) {
  const { tokens } = useView();
  const arms = ARM_ORDER.filter((a) => sine.arms.includes(a));
  const rows: SineRow[] = sine.people.flatMap((person) => arms.map((arm) => {
    const s = sine.sine[arm]?.[person]?.S2?.median_nmae, fixed = sine.fixed_angle_s2[arm]?.[person];
    return { arm, person, sine: s, fixed, ratio: s && fixed ? s / fixed : undefined };
  }));
  const ratios = rows.map((r) => r.ratio).filter((v): v is number => v !== undefined);
  const s1 = arms.flatMap((a) => sine.people.map((p) => sine.sine[a]?.[p]?.S1?.median_nmae)).filter((v): v is number => typeof v === 'number');
  const s2 = rows.map((r) => r.sine).filter((v): v is number => typeof v === 'number');
  const cols: Column<SineRow>[] = [
    { key: 'person', label: 'Subject', render: (r) => r.person },
    { key: 'arm', label: 'Model', render: (r) => ARM_NAME[r.arm] ?? r.arm },
    { key: 'sine', label: 'Sine nMAE', align: 'right', render: (r) => f3(r.sine), sort: (r) => r.sine ?? NaN },
    { key: 'fixed', label: 'Fixed-angle nMAE', align: 'right', render: (r) => f3(r.fixed), sort: (r) => r.fixed ?? NaN },
    { key: 'ratio', label: 'Ratio', align: 'right', render: (r) => (r.ratio ? `${r.ratio.toFixed(1)}×` : '–'), sort: (r) => r.ratio ?? NaN },
  ];
  const wavesFor = (p: string) => {
    const w = SINE_WAVES?.curves(spec, p, 0), b = SINE_WAVES?.positions(spec, p)[0];
    return w && b ? { w, b } : null;
  };
  const people = sine.people.filter((p) => wavesFor(p));
  const angleOf = (p: string) => {
    const a = SINE_WAVES?.angle(spec, p);
    return a ? { name: 'ankle angle', color: tokens.textMuted, t: a.t, v: a.v } : undefined;
  };
  return (
    <SectionCard testId="people-sine" title="Dynamic trials: sine movement"
      description={`The ankle moved in a slow 0.1 Hz sine. Session 2, scored from ${secs1(sine)} s into each trial; medians over ${seedsN([sine.seeds.length])}.`}>
      <Stack gap="lg">
        <Stack gap="xs">
          {ratios.length > 0 && <Text size="sm" fw={600}>On the sine trials both models' error is {range(ratios, (v) => v.toFixed(1))} times their fixed-angle error.</Text>}
          <DataTable columns={cols} rows={rows} rowKey={(r) => `${r.arm} ${r.person}`} dense minWidth={560} />
          <Note>Part of the extra error may come from the passive torque: during movement it is taken from the fixed-angle table, which leaves out any effect of the movement itself.</Note>
          {s1.length > 0 && <Text size="sm">On the session-1 sine trials the error is similar ({range(s1, f3)} against {range(s2, f3)} on session 2), so the extra error does not come from the change of session.</Text>}
        </Stack>
        {people.length > 0 && (
          <Stack gap="xs">
            <Text fw={600}>Measured and predicted torque: {title}</Text>
            <Text size="sm" c="dimmed">The session-2 sine trial of each subject, with the best and the worst seed (lowest and highest sine MAE), and the measured ankle angle underneath. Pick the other model in Setting above to see its runs.</Text>
            <SimpleGrid cols={1} spacing="lg">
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
                    <EChart label={`${p}: measured torque and ankle angle on the sine trial and the best and worst run of ${title}`} height={400}
                      option={waveOption(WAVE_SPAN, lines, tokens, false, 'active torque (Nm)', angleOf(p))} />
                  </div>
                );
              })}
            </SimpleGrid>
            <Note>The bottom panel is the ankle angle measured during the trial.</Note>
          </Stack>
        )}
      </Stack>
    </SectionCard>
  );
}

/** the latest scoring start (s) of any arm and person on session 2 */
const secs1 = (sine: SineData) => Math.max(...sine.arms.flatMap((a) => sine.people.map((p) => sine.sine[a]?.[p]?.S2?.from_s ?? 0)));
