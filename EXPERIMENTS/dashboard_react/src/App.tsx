import { useEffect, useState } from 'react';
import { AppShell, Group, SegmentedControl, Text } from '@mantine/core';
import { ViewProvider } from './state';
import { StudyTab } from './tabs/StudyTab';
import { WindowLengthTab } from './tabs/WindowLength';
import { HyperparameterTab } from './tabs/HyperparameterTab';
import { ReplicationTab } from './tabs/ReplicationTab';

export function App() {
  return (
    <ViewProvider>
      <Shell />
    </ViewProvider>
  );
}

type Page = 'runs' | 'window' | 'tuning' | 'people';
/** #page=window, #page=tuning or #page=people (old links: #page=final) opens that tab; any other address (#setting=…) is the runs tab */
function pageFromHash(): Page {
  const p = new URLSearchParams(window.location.hash.replace(/^#/, '')).get('page');
  return p === 'window' ? 'window' : p === 'people' ? 'people' : p === 'tuning' || p === 'final' ? 'tuning' : 'runs';
}

/** four tabs: each run by window length (with how to reproduce it), what window length does, the hyperparameter tuning, and the new people */
function Shell() {
  const [page, setPage] = useState<Page>(pageFromHash);
  useEffect(() => {
    const onHash = () => setPage(pageFromHash());
    window.addEventListener('hashchange', onHash);
    return () => window.removeEventListener('hashchange', onHash);
  }, []);
  const go = (p: string) => {
    const next: Page = p === 'window' || p === 'tuning' || p === 'people' ? p : 'runs';
    // the runs tab writes its own #setting=…; the others own #page=…
    window.history.replaceState(null, '', next === 'runs' ? window.location.pathname + window.location.search : `#page=${next}`);
    setPage(next);
    window.scrollTo(0, 0);
  };
  return (
    <AppShell header={{ height: 56 }} padding={0}>
      <AppShell.Header className="topbar">
        <Group h="100%" px="lg" wrap="nowrap" justify="space-between">
          <Text fw={600} size="md" className="brand" data-testid="built">EMG to ankle torque</Text>
          <SegmentedControl size="xs" value={page} onChange={go} aria-label="Page" data-testid="page-switch"
            data={[{ value: 'runs', label: 'Runs' }, { value: 'window', label: 'Window length' }, { value: 'tuning', label: 'Hyperparameter tuning' }, { value: 'people', label: 'New people' }]} />
        </Group>
      </AppShell.Header>
      <AppShell.Main className="app-main" id="main-content" tabIndex={-1}>
        <div className="tab-body page-study">
          {page === 'tuning' ? <HyperparameterTab /> : page === 'people' ? <ReplicationTab /> : page === 'window' ? <WindowLengthTab /> : <StudyTab />}
        </div>
      </AppShell.Main>
    </AppShell>
  );
}
