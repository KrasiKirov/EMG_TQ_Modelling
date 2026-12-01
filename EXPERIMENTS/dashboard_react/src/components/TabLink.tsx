import type { ReactNode } from 'react';

/** the page's tabs, by the #page=… value App reads ('sweep' is not a tab: it opens the Window length tab, at its top) */
export type TabId = 'tuning' | 'runs' | 'sweep' | 'people' | 'final' | 'raw';

const NAME: Record<TabId, string> = {
  tuning: 'Hyperparameter tuning', runs: 'Window length', sweep: 'window sweep',
  people: 'New subjects', final: 'Final models', raw: 'Raw torque prediction results',
};

/** a link that opens another tab of the page (App switches on the hash change); `setting` opens the Window length
 * tab on that setting. The text defaults to the tab's name. */
export function TabLink({ to, setting, children }: { to: TabId; setting?: string; children?: ReactNode }) {
  const href = to === 'runs' && setting ? `#setting=${encodeURIComponent(setting)}` : `#page=${to}`;
  return <a className="tab-link" href={href}>{children ?? NAME[to]}</a>;
}
