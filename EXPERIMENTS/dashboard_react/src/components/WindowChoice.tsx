import { DataTable, SectionCard, type Column } from './common';
import { choiceOf, DEFAULT } from '../lib/v2';
import { CELL_NAME } from '../lib/labels';

const f4 = (v: number) => (Number.isFinite(v) ? v.toFixed(4) : '–');

/** a tuned cell as a reader sees it: "reset, 0.5 s window", "carried, 2 s window", "reset, 0.2 s window, 75 % overlap" */
function cellText(cell: string): string {
  if (cell.startsWith('carry')) return CELL_NAME[cell] ?? cell;
  const m = /^w(\d+)_(?:o(\d+)|full)$/.exec(cell);
  return m ? `reset, ${Number(m[1]) / 100} s window${m[2] ? `, ${m[2]} % overlap` : ''}` : cell;
}

/** the window-length step on session 1: each length's tuned network on session-1 validation (full overlap only) */
export function WindowChoice() {
  const all = choiceOf(DEFAULT).cellWinners ?? [];
  // by score as shown (4 decimals); on a tie the 0.5 s reset window goes first
  const main = all.filter((r) => r.cell.startsWith('carry') || r.cell.endsWith('_full'))
    .sort((a, b) => f4(a.score).localeCompare(f4(b.score)) || +(b.cell === 'w50_full') - +(a.cell === 'w50_full'));
  const cols: Column<(typeof all)[number]>[] = [
    { key: 'cell', label: 'Memory and window', render: (r) => (r.chosen ? <b>{cellText(r.cell)}</b> : cellText(r.cell)) },
    { key: 'score', label: 'Validation nMAE (session 1)', align: 'right', render: (r) => f4(r.score) },
  ];
  return (
    <SectionCard testId="window-choice" title="Each length's tuned network (session 1)"
      description={<>Each length's best network is compared on session-1 validation, on the samples every length predicts, mean of
        the 6 subjects over seeds 0 and 1.</>}>
      <DataTable columns={cols} rows={main} rowKey={(r) => r.cell} dense minWidth={420}
        rowClass={(r) => (r.chosen ? 'selected-row' : undefined)} />
    </SectionCard>
  );
}
