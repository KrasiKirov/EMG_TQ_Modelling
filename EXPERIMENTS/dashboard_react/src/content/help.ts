// Text of the "Info" panel on the Window length tab: what every setting has in common.

import { allSeedCounts } from '../lib/v2';
import { seedsN } from '../lib/format';
import { ciLevelText } from '../lib/boxstats';

interface HelpSection { title?: string; items: [string, string][] }

export const HELP_SECTIONS: HelpSection[] = [
  {
    items: [
      ['Model', 'Every setting is a 64 units × 1 layer LSTM predicting active torque: the measured torque minus the passive torque at that angle. All reset window lengths use the 0.5 s reset window\'s hyperparameters, and all carried window lengths use the carried 2 s model\'s.'],
      ['Scoring', "Session-2 nMAE: the MAE divided by the 99th percentile of the subject's measured active torque on session 2. Scored from 1 s into each trial, or from the first prediction when that is later (the 2, 5 and 10 s reset windows). R² is computed within each trial (one angle)."],
      ['Seeds', `A seed sets the network's starting weights; the training data is always in time order (no shuffling). Each subject's value is the median over that setting's ${seedsN(allSeedCounts())}, and [lo, hi] is a confidence interval for that median (${ciLevelText(allSeedCounts())}).`],
    ],
  },
];
