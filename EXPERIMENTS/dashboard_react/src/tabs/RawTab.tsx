import { useEffect, useState } from 'react';
import { Group, Select, SimpleGrid, Stack, Text, Title } from '@mantine/core';
import { EChart } from '../components/EChart';
import { SectionCard } from '../components/common';
import { positionOption, type PositionSeries } from '../charts/raw';
import { waveOption, type WaveLine } from '../charts/options';
import { WAVE_SPAN } from '../lib/studyWaves';
import { RAW_MODELS, RAW_PEOPLE, RAW_WAVES, rawRuns, type RawModel } from '../lib/rawResults';
import { fmt, posLabel } from '../lib/format';
import { median } from '../lib/stats';
import { useView } from '../state';

const hashParams = () => new URLSearchParams(window.location.hash.replace(/^#/, ''));
/** the person in the address bar (#page=raw&person=KDN&model=reset); anything else, the first person */
function personFromHash(): string {
  const p = hashParams().get('person');
  return p && RAW_PEOPLE.includes(p) ? p : RAW_PEOPLE[0];
}
/** the model in the address bar; anything else, the 0.5 s window */
function modelFromHash(): RawModel['key'] {
  return hashParams().get('model') === 'carried' ? 'carried' : 'reset';
}

const seedText = (seeds: number[]) => (seeds.length ? `${seeds.length} seeds (${seeds[0]}–${seeds[seeds.length - 1]})` : 'no runs');

/** one person at a time: R², MAE and nMAE by position for both final models, then measured against predicted torque at every position */
export function RawTab() {
  const { tokens } = useView();
  const [person, setPerson] = useState(personFromHash);
  const [modelKey, setModelKey] = useState(modelFromHash);
  useEffect(() => {
    const h = `#page=raw&person=${encodeURIComponent(person)}&model=${modelKey}`;
    if (window.location.hash !== h) window.history.replaceState(null, '', h);
  }, [person, modelKey]);
  // each model keeps its colour across the page: carried orange, the 0.5 s window blue
  const models = RAW_MODELS.map((m) => ({ m, color: m.key === 'carried' ? tokens.b : tokens.a, runs: rawRuns(m, person) }));
  const series = (metric: 'r2' | 'mae' | 'nmae'): PositionSeries[] => models.filter((x) => x.runs)
    .map((x) => ({ name: x.m.name, color: x.color, positions: x.runs!.positions, values: x.runs![metric] }));
  const shown = models.find((x) => x.m.key === modelKey)!;
  const positions = shown.runs?.positions ?? [];
  return (
    <Stack gap="lg" data-testid="raw-page">
      <div className="page-heading">
        <Title order={2}>Raw torque prediction results</Title>
        <Text size="sm" c="dimmed">
          The two final models, the 0.5 s reset window and the carried 2 s model, at every ankle position, for
          the study's 6 people and the 2 new subjects. Each model learned from the person's session 1 and is tested on
          session 2, scored from 1 s into each trial; the target is active torque (measured torque minus the passive torque at that angle).
        </Text>
      </div>
      <div className="filters" data-testid="raw-filters">
        <Group gap="md" wrap="wrap" align="end">
          <Select label="Person" aria-label="Person" w={180} value={person} allowDeselect={false} data={RAW_PEOPLE} maxDropdownHeight={480}
            onChange={(v) => v && setPerson(v)} />
          <Select label="Model" aria-label="Model" w={240} value={modelKey} allowDeselect={false}
            data={RAW_MODELS.map((m) => ({ value: m.key, label: m.name }))} onChange={(v) => v && setModelKey(v as RawModel['key'])} />
        </Group>
        <Text size="sm" mt={6} data-testid="raw-showing">
          Showing: <b>{person}</b>
          {models.map((x) => <span key={x.m.key}> · {x.m.name}: {seedText(x.runs?.seeds ?? [])}</span>)}
        </Text>
      </div>
      <SectionCard testId="raw-scores" title={`Scores by position: ${person} (session 2)`}
        description="Both models, whichever is picked above. Point: the median over seeds; whiskers: the best to the worst seed. R² is computed within each trial (one angle); nMAE is the MAE divided by the 99th percentile of the person's measured active torque on session 2.">
        <SimpleGrid cols={{ base: 1, md: 3 }} spacing="md">
          <EChart label={`${person}: R² by position, both models`} height={300} option={positionOption(series('r2'), 'R²', 3, tokens)} />
          <EChart label={`${person}: MAE by position, both models`} height={300} option={positionOption(series('mae'), 'MAE (Nm)', 3, tokens)} />
          <EChart label={`${person}: nMAE by position, both models`} height={300} option={positionOption(series('nmae'), 'nMAE', 4, tokens)} />
        </SimpleGrid>
      </SectionCard>
      <SectionCard testId="raw-waves" title={`Measured and predicted torque at every position: ${person}, ${shown.m.name}`}
        description="The whole session-2 trial at each position, with the model's best and worst seed there (highest and lowest R²). Pick the other model above to see its curves.">
        <Stack gap="xl">
          {positions.map((pos, k) => (
            <div key={pos} className="subject-plot">
              <Text size="md" fw={600} mb={6}>{posLabel(pos, 3)} rad</Text>
              <PositionWave m={shown.m} color={shown.color} person={person} k={k} pos={pos} />
            </div>
          ))}
        </Stack>
      </SectionCard>
    </Stack>
  );
}

/** one model at one position: measured torque against its best and worst seed */
function PositionWave({ m, color, person, k, pos }: { m: RawModel; color: string; person: string; k: number; pos: number }) {
  const { tokens } = useView();
  const i = RAW_WAVES.positions(m.key, person).findIndex((b) => b.pos === pos);
  const b = RAW_WAVES.positions(m.key, person)[i];
  const w = i >= 0 ? RAW_WAVES.curves(m.key, person, i) : null;
  const runs = rawRuns(m, person);
  if (!b || !w || !runs) return <Text size="sm" c="dimmed">{m.name}: no predictions at this position.</Text>;
  const nmae = runs.nmae[k].filter(Number.isFinite);
  const medNmae = nmae.length ? median(nmae) : NaN;
  const lines: WaveLine[] = [
    { name: 'measured', color: tokens.ink, width: 1.8, data: w.measured.v, time: w.measured.t },
    { name: `best · seed ${b.best.seed}`, color, width: 1.4, data: w.best.v, time: w.best.t },
    { name: `worst · seed ${b.worst.seed}`, color: tokens.textMuted, width: 1.2, data: w.worst.v, time: w.worst.t },
  ];
  return (
    <div data-testid={`raw-wave-${m.key}-${k}`}>
      <Text size="sm" fw={600}>Median R² {fmt(b.median_r2)} · median nMAE {fmt(medNmae, 4)}</Text>
      <Text size="xs" c="dimmed" className="num" mb={4}>
        Best: R² {fmt(b.best.r2)}, MAE {fmt(b.best.mae)} Nm · Worst: R² {fmt(b.worst.r2)}, MAE {fmt(b.worst.mae)} Nm
      </Text>
      <EChart label={`${person} at ${posLabel(pos, 3)} rad, ${m.name}: measured torque and the best and worst seed`} height={280}
        option={waveOption(WAVE_SPAN, lines, tokens, false, 'active torque (Nm)')} />
    </div>
  );
}
