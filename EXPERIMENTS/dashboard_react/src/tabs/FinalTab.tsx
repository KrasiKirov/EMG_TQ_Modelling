import { List, Stack, Text, Title } from '@mantine/core';
import { DataTable, Note, SectionCard, type Column } from '../components/common';
import { EChart } from '../components/EChart';
import { changeOption, LIM } from '../charts/finalModel';
import { FINAL, pctChange, pValue, r2People, r2SignTest, type FinalPerson, type R2Person } from '../lib/finalModel';
import { TabLink } from '../components/TabLink';
import { armLabel, personMedian, PEOPLE as SWEEP_PEOPLE, pct, rankCheck, SHARED_FROM } from '../lib/windowSweep';
import { useView } from '../state';
import { choiceOf, DEFAULT, personScore, runsOf } from '../lib/results';
import { timesOf } from '../lib/v2';
import { median } from '../lib/stats';
import { MODELS, runsOfModel, isCellWinner, settingOf } from '../lib/tuning';
import { replicationRows } from '../lib/replication';
import { SINE } from '../lib/sine';
import { posLabel, secs } from '../lib/format';

const f4 = (v: number) => (Number.isFinite(v) ? v.toFixed(4) : '–');
const f3 = (v: number) => (Number.isFinite(v) ? v.toFixed(3) : '–');
const pc = (share: number) => `${(share * 100).toFixed(1)} %`;
/** a signed R² gap; tiny gaps get one more decimal so they do not read as 0 */
const gap = (v: number) => `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(Math.abs(v) < 1e-4 ? 5 : 4)}`;
/** a setting's median session-2 score over the study's 6 people */
const s2 = (id: string, m: 'nmae' | 'mae') => median(runsOf(id).map((p) => personScore(p, m)));
/** a setting's median training time per session-2 run, in minutes */
const trainMin = (id: string) => median(timesOf(id).people.flatMap((p) => p.seconds)) / 60;
/** the two final models: the 0.5 s reset window (shown first) and the carried 2 s model (A0, the session-1 pick) */
const RESET = MODELS.reset.setting;
const CARRIED = DEFAULT;

/** the conclusion: two final models with the same error, the 0.5 s reset window first (lowest session-2 error in the
 * window sweep) and the carried 2 s model (the session-1 pick), the steps that led there, and their head to head on all 8 people */
export function FinalTab() {
  const { tokens } = useView();
  const a = FINAL.all;
  const seeds = FINAL.people[0]?.seeds ?? [];
  const winners = choiceOf(DEFAULT).cellWinners ?? [];
  const pick = winners.find((r) => r.chosen), other = winners.find((r) => r.cell === MODELS.reset.cell);
  const r2rows = r2People();
  const maxGap = Math.max(...r2rows.map((r) => r.medianDiff));
  const rank = rankCheck('w50');
  // seed against seed, over all 8 people: how far single trained networks differ
  const seedChanges = FINAL.people.flatMap((p) => p.seed_changes);
  const nStudy = FINAL.people.filter((p) => p.group === 'study').length;
  const fresh = FINAL.people.filter((p) => p.group === 'new');
  const resetLower = a.n - a.final_lower;
  const maeGap = Math.abs(s2(CARRIED, 'mae') - s2(RESET, 'mae'));
  const cols: Column<FinalPerson>[] = [
    { key: 'person', label: 'Person', render: (r) => r.person, sort: (r) => r.person },
    { key: 'other', label: '0.5 s reset nMAE', align: 'right', render: (r) => f4(r.other), sort: (r) => r.other },
    { key: 'final', label: 'Carried 2 s nMAE', align: 'right', render: (r) => f4(r.final), sort: (r) => r.final },
    { key: 'change', label: 'Carried against 0.5 s', align: 'right', render: (r) => pctChange(r.change), sort: (r) => r.change },
    { key: 'seeds', label: 'Seeds where carried is lower', align: 'right', render: (r) => `${r.seeds_final_lower} of ${r.seeds.length}`, sort: (r) => r.seeds_final_lower },
    { key: 'pos', label: 'Positions where carried is lower', align: 'right', render: (r) => `${r.positions_final_lower} of ${r.positions}`, sort: (r) => r.positions_final_lower },
  ];
  return (
    <Stack gap="lg" data-testid="final-page">
      <div className="page-heading">
        <Title order={2}>Two final models: the 0.5 s reset window and the carried 2 s model</Title>
        <Text size="sm" c="dimmed">
          Two final models with the same error. The <b>0.5 s reset window</b> had the lowest session-2 error in the window
          sweep (median nMAE {f3(s2(RESET, 'nmae'))}, {s2(RESET, 'mae').toFixed(2)} Nm), and the most consistently. The <b>carried
          2 s model</b>, the session-1 pick, is within {maeGap.toFixed(2)} Nm of it ({s2(CARRIED, 'mae').toFixed(2)} Nm). Head to head
          on all 8 people the two are within the study's 5 % threshold for a real difference ({pctChange(a.median)} at the
          median; no test finds a difference), so both are kept. The 0.5 s window is the simpler one to run in real time; the
          carried model trains in half the time. The 0.5 s window was picked after session 2 was seen, so its session-2 score
          is slightly optimistic.
        </Text>
      </div>
      <SectionCard testId="final-why" title="Why both, and why the 0.5 s window first">
        <Stack gap="sm">
          <div>
            <Text size="sm" fw={600}>The 0.5 s reset window</Text>
            <List size="sm" spacing={4}>
              <List.Item>Lowest session-2 error of all ten window settings in the <TabLink to="sweep" />: median nMAE
                {' '}{f3(s2(RESET, 'nmae'))} ({s2(RESET, 'mae').toFixed(2)} Nm).</List.Item>
              <List.Item>Not a one-off: by the median over people it is first in {rank.firstSeeds} of the {rank.seeds} seeds and in
                the top 3 for {rank.top3Seeds === rank.seeds ? `all ${rank.seeds}` : `${rank.top3Seeds}`}; over all
                {' '}{rank.resamples.toLocaleString('en-US')} resamples of the 6 people it is first in {pc(rank.firstShare)}, more than any
                other setting (next: {armLabel(rank.nextBest.arm).replace(/ \(final\)$/, '').replace(/^carried, /, 'carried state with a ').replace(/^reset, /, 'reset ')}, {pc(rank.nextBest.share)}).</List.Item>
              <List.Item>The simplest model: it needs only the last 0.5 s of EMG and carries no state through the trial, so each
                prediction stands alone.</List.Item>
            </List>
          </div>
          <div>
            <Text size="sm" fw={600}>The carried 2 s model, very close</Text>
            <List size="sm" spacing={4}>
              <List.Item>{s2(CARRIED, 'mae').toFixed(2)} Nm against {s2(RESET, 'mae').toFixed(2)} Nm: {maeGap.toFixed(2)} Nm apart in median
                session-2 error.</List.Item>
              <List.Item>The lowest session-1 validation error of every window ({f4(pick?.score ?? NaN)} against
                {' '}{f4(other?.score ?? NaN)}), picked before session 2 was opened.</List.Item>
              <List.Item>Head to head on all 8 people: {pctChange(a.median)} at the median, inside the study's 5 %; no test finds a
                difference (p = {pValue(a.p_flip)}). The 0.5 s window is lower for {resetLower} of {a.n} people.</List.Item>
              <List.Item>The new subjects split: isometric {replicationRows().map((r) => `${r.person} ${f3(r.fin)} against ${f3(r.other)}`).join(', ')}
                {SINE ? <>; sine trials {SINE.people.map((p) => `${p} ${f3(SINE!.sine.A0?.[p]?.S2?.median_nmae ?? NaN)} against ${f3(SINE!.sine.w50?.[p]?.S2?.median_nmae ?? NaN)}`).join(', ')}</> : null}
                {' '}(carried against 0.5 s). Neither model wins everywhere.</List.Item>
            </List>
          </div>
          <Text size="sm">
            <b>Why both:</b> they tie on error, each wins one stage (the 0.5 s window session 2, the carried model session-1
            validation), and they are different designs, reset memory against carried memory. Keeping both lets the next team choose
            by use: the 0.5 s window for real-time simplicity, the carried model for faster training
            ({trainMin(CARRIED).toFixed(0)} min per run against {trainMin(RESET).toFixed(0)}) and a slightly higher R² (by at most
            {' '}{gap(maxGap)} per person, a second look; below).
          </Text>
        </Stack>
      </SectionCard>
      <SectionCard testId="final-steps" title="How the two final models were chosen">
        <List type="ordered" size="sm" spacing={6}>
          <List.Item><b><TabLink to="tuning" /></b> (session 1 only): each window length's network was tuned (units,
            layers, dropout, learning rate).</List.Item>
          <List.Item><b><TabLink to="runs" setting={RESET} /></b>: on session-1 validation, before session 2 was opened, the
            carried state with a 2 s window had the lowest error and was the pick ({f4(pick?.score ?? NaN)}); the 0.5 s and 1 s
            reset windows tied just behind ({f4(other?.score ?? NaN)}). The <TabLink to="sweep" /> then ran both kinds of network
            at 0.5–10 s windows on session 2, and the 0.5 s reset window had the lowest median error.</List.Item>
          <List.Item><b><TabLink to="people" /></b>: KDN and KLL ran both models, as a check on people the choices never saw.</List.Item>
          <List.Item><b>Head to head</b> (below): both models on all 8 people, matched seed by seed (the same seeds 10–14) and
            scored on the same samples. No test finds a difference in nMAE ({pctChange(a.median)} at the median, under the
            study's 5 %). {nStudy} of the 8 are the people whose session 2 picked the 0.5 s window, which favours it; on the
            {' '}{fresh.length} new people alone: {fresh.map((p) => `${p.person} ${pctChange(p.change)}`).join(', ')}.</List.Item>
          <List.Item><b>Both are final</b>, the 0.5 s window first. The choice was made after every result had been seen and is
            logged in EXPERIMENTS/protocol/deviations.json, with the earlier entries of 30 Nov (0.5 s window alone, then the
            carried model alone) that it replaces.</List.Item>
        </List>
      </SectionCard>
      <Settings />
      <SectionCard testId="final-change" title="Head to head: the two final models, all 8 people"
        description={`Each person's session-2 nMAE change, the carried 2 s model against the 0.5 s reset window. Large dot: the carried model's median over seeds ${seeds[0]}–${seeds[seeds.length - 1]} against the 0.5 s window's median (so it need not sit in the middle of the small dots); small dots: each seed against the same seed of the other model (an arrow: beyond ±${LIM} %). Below 0, the carried model has the lower error; above 0, the 0.5 s window. Last row: the mean of the 8 large dots with its exact 95 % interval. Shaded: within ±5 % (the study's threshold for a real difference) and ±10 %. These are medians over ${seeds.length} seeds per person; single trained networks differ much more (seed against seed, ${pctChange(Math.min(...seedChanges))} to ${pctChange(Math.max(...seedChanges))}).`}>
        <EChart label="Change in nMAE of the carried 2 s model against the 0.5 s reset window, per person and the mean" height={380}
          option={changeOption(FINAL, tokens)} />
      </SectionCard>
      <SectionCard testId="final-tests" title="The tests"
        description="Exact tests: each one works through every way the 8 people's changes could have come out if the two models were the same, so the p-values are counted, not approximated.">
        <List size="sm" spacing={6} data-testid="final-test-list">
          <List.Item>Carried against 0.5 s: mean change {pctChange(a.mean)} (median {pctChange(a.median)}); the carried model has the
            lower nMAE for {a.final_lower} of {a.n} people, the 0.5 s window for {resetLower}; {a.seeds_final_lower} of {a.seeds} seeds and
            {' '}{a.positions_final_lower} of {a.positions} positions favour the carried model.</List.Item>
          <List.Item><b>Is there a difference in nMAE?</b> No: sign-flip permutation p = {pValue(a.p_flip)} (each person's change flipped in
            sign every possible way), Wilcoxon p = {pValue(a.p_wilcoxon)} (the same on the changes' ranks), sign test
            p = {pValue(a.p_sign)} (only how many people are lower).</List.Item>
          <List.Item><b>How big could it be?</b> Exact 95 % interval {pctChange(a.ci[0])} to {pctChange(a.ci[1])}; resampling people,
            then seeds: {pctChange(a.boot_ci[0])} to {pctChange(a.boot_ci[1])}.
            {a.boot_ci[0] < -Math.log1p(0.1) && <> That second interval reaches past −10 %: once the seeds are resampled too, single
              bad seeds (such as the 0.5 s window's seed 10 on KLL) can count, so the equivalence holds for the medians over seeds,
              not for every seed.</>}</List.Item>
          <List.Item><b>Are they equivalent?</b> A second look: these equivalence margins were chosen after the results were
            seen and are in no protocol. Within ±5 %, the study's own threshold: not shown (exact TOST p = {pValue(a.tost['5'])}:
            two one-sided tests, one that the change is above −5 % and one that it is below +5 %; both must pass); 8 people are
            too few to rule out a gap that small. Within ±10 %: shown (p = {pValue(a.tost['10'])}).</List.Item>
          <List.Item>With each person's mean over seeds instead of the median: {pctChange(a.seed_mean.mean)}, p = {pValue(a.seed_mean.p_flip)}.
            {' '}The mean is pulled by single seeds (on KLL's seed 10 the 0.5 s window's error is more than twice the carried model's), so the
            {' '}median is the headline.</List.Item>
        </List>
        <div style={{ marginTop: 12 }}><WhyNumbersDiffer /></div>
      </SectionCard>
      <R2Card />
      <SectionCard testId="final-people" title="Per person (session 2)"
        description="Median over seeds. nMAE: the MAE divided by the 99th percentile of the person's measured active torque on session 2.">
        <DataTable columns={cols} rows={FINAL.people} rowKey={(r) => r.person} rowTestId={(r) => `final-row-${r.person}`} dense minWidth={760} />
        <Note>
          Both models are scored from {FINAL.score_from_s} s into each trial (later if either starts predicting later), on the
          samples both predict. {FINAL.dropped.samples} of {FINAL.dropped.of.toLocaleString('en-US')} samples are left out: on
          23 Nov the measured-torque target was corrected at the trial edges, and runs trained after that (some of the 0.5 s
          window's) have a slightly different target in the last 0.1 s of some trials, so those samples cannot be compared.
        </Note>
      </SectionCard>
    </Stack>
  );
}

interface Row { what: string; reset: string; carried: string; note: string }

/** the two final models side by side: what each is, its hyperparameters and its scores on every set */
function Settings() {
  const rs = settingOf(RESET), cs = settingOf(CARRIED);
  const check = (m: 'reset' | 'carried') => { const t = runsOfModel(m).find(isCellWinner); return t && t.check !== null ? f4(t.check) : '–'; };
  const net = (st: typeof rs) => `LSTM, ${st.units} units × ${st.layers} layer${st.layers === 1 ? '' : 's'}`;
  const rep = replicationRows();
  const sine = (arm: string) => (SINE ? SINE.people.map((p) => `${p} ${f3(SINE!.sine[arm]?.[p]?.S2?.median_nmae ?? NaN)}`).join(', ') : '');
  const rows: Row[] = [
    { what: 'Input', reset: 'EMG envelope', carried: 'EMG envelope', note: 'Causal envelope (2 Hz low-pass), so both can run in real time; one prediction per sample.' },
    { what: 'Memory', reset: 'Reset every window', carried: 'Carried through the trial',
      note: 'The 0.5 s window sees only the last 0.5 s of EMG for each prediction. The carried model\'s LSTM state runs from the start of the trial; its 2 s training windows set how far back the weight updates reach.' },
    { what: 'Network', reset: net(rs), carried: net(cs), note: '64 units is the cap.' },
    { what: 'Dropout', reset: String(rs.dropout), carried: String(cs.dropout), note: 'Tuned (searched 0–0.3).' },
    { what: 'Learning rate', reset: String(rs.lr), carried: String(cs.lr), note: 'Tuned (searched 0.0003–0.03).' },
    { what: 'Batch', reset: String(rs.batch ?? '–'), carried: 'One per training trial', note: 'Tuned for the 0.5 s window; not for the carried model, whose training trials run side by side, each carrying its own memory.' },
    { what: 'Training', reset: 'Nadam, squared error, ≤ 400 epochs', carried: 'Nadam, squared error, ≤ 400 epochs',
      note: `Learning rate halved after 6 flat epochs, early stop after 15, no shuffling; about ${trainMin(RESET).toFixed(0)} min (0.5 s) and ${trainMin(CARRIED).toFixed(0)} min (carried) per run.` },
    { what: 'Validation nMAE', reset: check('reset'), carried: check('carried'), note: "Session 1, mean of the 6 people over seeds 0 and 1 (the tuning's seed check)." },
    { what: 'Session-2 nMAE', reset: f3(s2(RESET, 'nmae')), carried: f3(s2(CARRIED, 'nmae')),
      note: `Median of the 6 people (${s2(RESET, 'mae').toFixed(2)} and ${s2(CARRIED, 'mae').toFixed(2)} Nm). Person by person the two are about equal (head to head below).` },
    { what: 'New subjects', reset: rep.map((r) => `${r.person} ${f3(r.other)}`).join(', '), carried: rep.map((r) => `${r.person} ${f3(r.fin)}`).join(', '),
      note: 'Session-2 nMAE.' },
    ...(SINE ? [{ what: 'Sine trials', reset: sine('w50'), carried: sine('A0'),
      note: 'Session-2 nMAE on slow sine movements, never seen in training. Neither model is better on both people.' }] : []),
  ];
  const cols: Column<Row>[] = [
    { key: 'what', label: 'Setting', render: (r) => <b>{r.what}</b>, width: 130 },
    { key: 'reset', label: '0.5 s reset window', render: (r) => r.reset, width: 190 },
    { key: 'carried', label: 'Carried 2 s', render: (r) => r.carried, width: 190 },
    { key: 'note', label: 'Note', render: (r) => r.note },
  ];
  return (
    <SectionCard testId="final-settings" title="The two final models"
      description={<>Every run of each model uses these values; the <TabLink to="tuning" /> tab shows how each was found.</>}>
      <DataTable columns={cols} rows={rows} rowKey={(r) => r.what} dense minWidth={860} />
    </SectionCard>
  );
}

/** the three numbers the page gives for the same comparison, and why they differ */
function WhyNumbersDiffer() {
  const eff = SWEEP_PEOPLE.map((p) => Math.log(personMedian('carry200', p) / personMedian('w50', p)));
  return (
    <Note>
      <b>Why the page shows three numbers for this comparison.</b> The Window length tab gives the median person's error
      for each model, {f3(s2(RESET, 'nmae'))} (0.5 s) against {f3(s2(CARRIED, 'nmae'))} (carried); the person at the median
      is not the same for both models, so this compares levels, not people. The <TabLink to="sweep" /> on the same tab compares
      person by person, {pct(median(eff))} at the median of the 6 people, scored from {secs(SHARED_FROM)} s. This tab
      compares person by person on all 8 people, scored from {FINAL.score_from_s} s: {pctChange(FINAL.all.mean)} on
      average. All three find no clear difference in error.
    </Note>
  );
}

/** both final models' session-2 R² by position: the head to head above uses nMAE only */
function R2Card() {
  const rows = r2People();
  const t = r2SignTest(rows);
  const higher = rows.reduce((n, r) => n + r.higher, 0), of = rows.reduce((n, r) => n + r.positions, 0);
  const diffs = rows.map((r) => r.medianDiff);
  const medAgree = rows.filter((r) => r.finalMedian > r.otherMedian).length;
  const hardUp = rows.filter((r) => r.final > r.other), hardDown = rows.filter((r) => r.final < r.other);
  const hardMax = Math.max(...hardUp.map((r) => r.final - r.other));
  const cols: Column<R2Person>[] = [
    { key: 'person', label: 'Person', render: (r) => r.person },
    { key: 'diff', label: 'R² gap (median over positions)', align: 'right', render: (r) => gap(r.medianDiff), sort: (r) => r.medianDiff },
    { key: 'higher', label: 'Positions carried higher', align: 'right', render: (r) => `${r.higher} of ${r.positions}`, sort: (r) => r.higher },
    { key: 'med', label: 'Median R²: carried / 0.5 s', align: 'right', render: (r) => `${r.finalMedian.toFixed(3)} / ${r.otherMedian.toFixed(3)}` },
    { key: 'pos', label: 'Hardest position', align: 'right', render: (r) => `${posLabel(r.hardest, 3)} rad` },
    { key: 'final', label: 'Carried R² there', align: 'right', render: (r) => r.final.toFixed(2), sort: (r) => r.final },
    { key: 'other', label: '0.5 s R² there', align: 'right', render: (r) => r.other.toFixed(2), sort: (r) => r.other },
  ];
  return (
    <SectionCard testId="final-r2" title="R² by position (session 2)"
      description={`A second look, not planned in advance and made after the nMAE result was seen; the head to head above uses nMAE. Each person's median over positions of the R² gap (carried minus 0.5 s, median over seeds 10–14 at each position) is above 0 for ${t.positive} of ${t.n} people (exact sign test p = ${pValue(t.p)}), but the gaps are small: ${gap(Math.min(...diffs))} to ${gap(Math.max(...diffs))} per person. Comparing each person's median R² instead, the carried model is higher for ${medAgree} of ${t.n}. Over all positions it is higher at ${higher} of ${of}. At each person's hardest position it is higher for ${hardUp.length} (by up to ${hardMax.toFixed(2)}) and lower for ${hardDown.length} (${hardDown.map((r) => r.person).join(', ')}).`}>
      <Stack gap="sm">
        <DataTable columns={cols} rows={rows} rowKey={(r) => r.person} dense minWidth={760} />
        <Note>
          R² compares the error with how
          much the torque varies within the trial, so it can turn negative at a position where the torque barely changes even
          when the error in Nm is small; nMAE does not. Every position's curves are on the <TabLink to="raw" /> tab.
        </Note>
      </Stack>
    </SectionCard>
  );
}
