// Text of the "Info" panel on the Runs tab: what every run has in common.

import { allSeedCounts } from '../lib/results';
import { seedsN } from '../lib/format';
import { ciLevelText } from '../lib/boxstats';

interface HelpSection { title?: string; items: [string, string][] }

export const HELP_SECTIONS: HelpSection[] = [
  {
    items: [
      ['Model', 'A 64 units × 1 layer LSTM predicting active torque: the measured torque minus the passive torque at that angle. Each length in the tuning got its own values (reset windows of 0.2, 0.5 and 1 s; carried state with 2, 5 and 10 s windows). Here, the 0.2 s and 0.5 s reset windows and the carried 2 s model use their own tuned values; every other length is a window-sweep run that reuses the 0.5 s window\'s or the carried 2 s model\'s values unchanged.'],
      ['Data', "Each person's model trains on session 1 and is tested on session 2."],
      ['Scoring', 'From 1 s into each trial, or from the first prediction when that is later (2, 5 and 10 s windows). R² is computed within each trial (one angle).'],
      ['Seeds', `A seed fixes the network's starting weights and its dropout masks; the training data is always in the same order (time order, no shuffling). Each person's value is the median over that setting's ${seedsN(allSeedCounts())}; [lo, hi] is a confidence interval for that median over seeds, covering ${ciLevelText(allSeedCounts())}.`],
    ],
  },
];
