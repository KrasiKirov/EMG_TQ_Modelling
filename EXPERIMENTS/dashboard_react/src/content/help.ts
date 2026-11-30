// Text of the "How to use this page" panel on the Runs tab.
import { ciLevelText } from '../lib/boxstats';
import { allSeedCounts } from '../lib/results';

interface HelpSection { title?: string; items: [string, string][] }

export const HELP_SECTIONS: HelpSection[] = [
  {
    items: [
      ['Settings', 'Every setting is a tuned 64 units × 1 layer LSTM predicting active torque. A0 (carried state, 2 s chunks) and the 0.2 s and 0.5 s reset windows come from the main study, pre-registered on 18 Nov 2026 (files and code call it study v2). The other lengths come from the window sweep that followed (EXPERIMENTS/protocol/window_sweep.json).'],
      ['Filters', 'Memory first (reset at every window, or carried through the trial), then window length: the reset window, or the chunk a carried-state run trains on. A greyed-out value was not run with the choice to its left.'],
      ['Link', 'The address bar keeps the selected setting (#setting=<id>); copy it to share the same view.'],
    ],
  },
  {
    title: 'What is measured',
    items: [
      ['Session 1 → session 2', 'Each person\'s model learns from session 1 and predicts all of session 2, which it never saw and which was not used to choose anything.'],
      ['Positions', 'Fixed ankle angles per person, in radians.'],
      ['Active torque', 'Measured torque minus the passive torque from that session\'s relaxed holds (YES: trial worksheet; IES: experiment-sheet values).'],
      ['Scoring start', 'From 1 s into each trial, or from the first prediction when that is later (2, 5 and 10 s windows).'],
    ],
  },
  {
    title: 'Reading the numbers',
    items: [
      ['nMAE', 'Mean absolute error at each position divided by the 99th percentile of the person\'s measured active torque on session 2, then the mean over positions. Lets people with small and large torques be compared.'],
      ['MAE (Nm)', 'The same error without the division.'],
      ['R² per position', 'Within one trial (one angle): 1 = perfect, 0 = no better than the trial\'s mean.'],
      ['Seeds', 'A seed sets the network\'s random starting weights. A0: seeds 10–19; other settings 10–12 or 10–14. Each person\'s value is the median over seeds; [lo, hi] is an interval for that median (training randomness only); it covers ' + ciLevelText(allSeedCounts()) + '.'],
    ],
  },
];
