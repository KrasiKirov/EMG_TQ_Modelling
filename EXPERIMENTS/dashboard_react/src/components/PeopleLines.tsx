import { useState } from 'react';
import { Checkbox, Group, Text } from '@mantine/core';
import { EChart } from './EChart';
import { allPeopleOption, type PersonLine } from '../charts/study';
import { useView } from '../state';

/** the by-position chart with one checkbox per person; colours follow ``order``, so unticking someone repaints no one */
export function PeopleLines({ lines, order, m, label, height = 400, over }: { lines: PersonLine[]; order: string[]; m: 'nmae' | 'r2'; label: string; height?: number; over?: string }) {
  const { tokens } = useView();
  const [hidden, setHidden] = useState<string[]>([]);
  const people = lines.map((l) => l.subj);
  const shown = lines.filter((l) => !hidden.includes(l.subj));
  return (
    <div>
      <Checkbox.Group value={people.filter((p) => !hidden.includes(p))} onChange={(v) => setHidden(people.filter((p) => !v.includes(p)))}>
        <Group gap="md" mb="xs" data-testid="people-checks">
          {people.map((p) => <Checkbox key={p} value={p} label={p} size="xs" />)}
        </Group>
      </Checkbox.Group>
      {shown.length
        ? <EChart label={label} height={height} option={allPeopleOption(shown, order, m, tokens, over)} />
        : <Text size="sm" c="dimmed">No one selected.</Text>}
    </div>
  );
}
