import { Stack, Text } from '@mantine/core';
import { DataTable, SectionCard, type Column } from './common';
import { TabLink } from './TabLink';
import { choiceOf, CONFIRM, DEFAULT } from '../lib/results';
import { CELL_NAME } from '../lib/labels';
import { MODELS } from '../lib/tuning';

const f4 = (v: number) => (Number.isFinite(v) ? v.toFixed(4) : '–');
const cap = (t: string) => t[0].toUpperCase() + t.slice(1);

/** a tuned cell as a reader sees it: "reset, 0.5 s window", "carried, 2 s window", "reset, 0.2 s window, 75 % overlap" */
function cellText(cell: string): string {
  if (cell.startsWith('carry')) return CELL_NAME[cell] ?? cell;
  const m = /^w(\d+)_(?:o(\d+)|full)$/.exec(cell);
  return m ? `reset, ${Number(m[1]) / 100} s window${m[2] ? `, ${m[2]} % overlap` : ''}` : cell;
}

/** the window-length step on session 1: each length's tuned network on session-1 validation, and the pick (A0) */
export function WindowChoice() {
  const all = choiceOf(DEFAULT).cellWinners ?? [];
  // by score as shown (4 decimals); among equal shown scores, the 0.5 s window (a final model) first
  const main = all.filter((r) => r.cell.startsWith('carry') || r.cell.endsWith('_full'))
    .sort((a, b) => f4(a.score).localeCompare(f4(b.score)) || Number(b.cell === MODELS.reset.cell) - Number(a.cell === MODELS.reset.cell));
  const overlap = all.filter((r) => !main.includes(r));
  const best = all.find((r) => r.chosen)!;
  // the next ones, with any that tie at the shown precision
  const rest = main.filter((r) => !r.chosen);
  const next = rest.filter((r) => f4(r.score) === f4(rest[0].score));
  const lengths = (cells: string[]) => {
    const xs = cells.map((c) => cellText(c).replace(/^reset, | window$/g, ''));
    return xs.length > 1 ? `${xs.slice(0, -1).join(', ')} and ${xs[xs.length - 1]}` : xs[0];
  };
  const f1 = CONFIRM.families.F1 as Record<string, { decision: string }>;
  const notTuned = Object.entries(f1).filter(([, c]) => c.decision.startsWith('not')).map(([cell]) => cell);
  const cols: Column<(typeof all)[number]>[] = [
    { key: 'cell', label: 'Memory and window', render: (r) => (r.chosen || r.cell === MODELS.reset.cell ? <b>{cellText(r.cell)} (final)</b> : cellText(r.cell)) },
    { key: 'score', label: 'Validation nMAE (session 1)', align: 'right', render: (r) => f4(r.score) },
  ];
  return (
    <SectionCard testId="window-choice" title="Each length's tuned network (session 1)"
      description={<>Before session 2 was opened. Each window length's network was tuned on the <TabLink to="tuning" /> tab;
        here each length's best network is compared on session-1 validation, on the samples every length predicts, mean of
        the 6 people over seeds 0 and 1. The lowest, the carried 2 s model, became the session-1 pick, one of the two final models.</>}>
      <Stack gap="sm">
        <DataTable columns={cols} rows={main} rowKey={(r) => r.cell} dense minWidth={420}
          rowClass={(r) => (r.chosen || r.cell === MODELS.reset.cell ? 'selected-row' : undefined)} />
        <Text size="sm">
          {cap(cellText(best.cell))} had the lowest error, {f4(best.score)}; next {next.length > 1
            ? `were the ${lengths(next.map((r) => r.cell))} reset windows` : `was ${cellText(next[0].cell)}`} at {f4(next[0].score)}.
          {overlap.length > 0 && <> The {overlap.length} versions of the shorter windows with less overlap also competed; none
            came lower.</>}
          {notTuned.length > 0 && <> The {lengths(notTuned)} reset windows were not tuned (time budget).</>}
          {' '}The window sweep below then tests every length on session 2.
        </Text>
      </Stack>
    </SectionCard>
  );
}
