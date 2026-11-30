import { useEffect, useState } from 'react';
import { AppShell, Group, SegmentedControl, Text } from '@mantine/core';
import { ViewProvider } from './state';
import { StudyTab } from './tabs/StudyTab';
import { HyperparameterTab } from './tabs/HyperparameterTab';
import { ReplicationTab } from './tabs/ReplicationTab';
import { DynamicTab } from './tabs/DynamicTab';

export function App() {
  return (
    <ViewProvider>
      <Shell />
    </ViewProvider>
  );
}

type Page = 'runs' | 'tuning' | 'people' | 'dynamic';
/** #page=tuning, #page=people or #page=dynamic (old links: #page=final) opens that tab; any other address (#setting=…, old #page=window) is the runs tab */
function pageFromHash(): Page {
  const p = new URLSearchParams(window.location.hash.replace(/^#/, '')).get('page');
  return p === 'people' ? 'people' : p === 'dynamic' ? 'dynamic' : p === 'tuning' || p === 'final' ? 'tuning' : 'runs';
}

/** four tabs: each run by window length (with the window sweep and how to reproduce it), the hyperparameter tuning, the new people, and their dynamic (sine) trials */
function Shell() {
  const [page, setPage] = useState<Page>(pageFromHash);
  useEffect(() => {
    const onHash = () => setPage(pageFromHash());
    window.addEventListener('hashchange', onHash);
    return () => window.removeEventListener('hashchange', onHash);
  }, []);
  const go = (p: string) => {
    const next: Page = p === 'tuning' || p === 'people' || p === 'dynamic' ? p : 'runs';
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
            data={[{ value: 'runs', label: 'Runs' }, { value: 'tuning', label: 'Hyperparameter tuning' }, { value: 'people', label: 'New people' }, { value: 'dynamic', label: 'Dynamic trials' }]} />
        </Group>
      </AppShell.Header>
      <AppShell.Main className="app-main" id="main-content" tabIndex={-1}>
        <div className="tab-body page-study">
          {page === 'tuning' ? <HyperparameterTab /> : page === 'people' ? <ReplicationTab /> : page === 'dynamic' ? <DynamicTab /> : <StudyTab />}
        </div>
      </AppShell.Main>
    </AppShell>
  );
}
