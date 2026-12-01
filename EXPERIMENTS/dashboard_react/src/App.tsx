import { useEffect, useState } from 'react';
import { useScrollFade } from './components/useScrollFade';
import { AppShell, Group, SegmentedControl, Stack, Text } from '@mantine/core';
import { SectionCard } from './components/common';
import { MachineInfo } from './components/MachineInfo';
import { ViewProvider } from './state';
import { StudyTab } from './tabs/StudyTab';
import { HyperparameterTab } from './tabs/HyperparameterTab';
import { ReplicationTab } from './tabs/ReplicationTab';
import { RawTab } from './tabs/RawTab';
import { FinalTab } from './tabs/FinalTab';

export function App() {
  return (
    <ViewProvider>
      <Shell />
    </ViewProvider>
  );
}

type Page = 'runs' | 'tuning' | 'people' | 'final' | 'raw';
/** #page=people (and old #page=dynamic), #page=final or #page=raw opens that tab; #setting=…, #page=runs and #page=sweep (and old #page=window: the window sweep is on the runs tab) the runs tab; anything else, the tuning tab (first) */
function pageFromHash(): Page {
  const h = new URLSearchParams(window.location.hash.replace(/^#/, ''));
  const p = h.get('page');
  if (p === 'sweep' || p === 'window') return 'runs';
  if (p === 'people' || p === 'dynamic') return 'people';
  if (p === 'final' || p === 'raw') return p;
  return h.has('setting') || p === 'runs' ? 'runs' : 'tuning';
}

/** five tabs: the hyperparameter tuning, the window length (each length on session 1, the window sweep over all lengths on session 2, then each setting and how to reproduce it), the new people (isometric and sine trials), the two final models, and both models' torque at every position */
function Shell() {
  const [page, setPage] = useState<Page>(pageFromHash);
  const switchRef = useScrollFade<HTMLDivElement>();
  useEffect(() => {
    // a link to another tab (TabLink) changes the hash
    const onHash = () => setPage(pageFromHash());
    window.addEventListener('hashchange', onHash);
    return () => window.removeEventListener('hashchange', onHash);
  }, []);
  useEffect(() => {
    window.scrollTo(0, 0);   // every tab opens at its top
    // on a narrow screen the header scrolls sideways: keep the open tab's label in view
    const el = switchRef.current?.querySelector<HTMLElement>('[data-active]');
    el?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  }, [page, switchRef]);
  const go = (p: string) => {
    const next: Page = p === 'tuning' || p === 'people' || p === 'final' || p === 'raw' ? p : 'runs';
    // the runs tab writes its own #setting=… once shown; the others own #page=…
    window.history.replaceState(null, '', next === 'runs' ? '#page=runs' : `#page=${next}`);
    setPage(next);
    window.scrollTo(0, 0);
  };
  return (
    <AppShell header={{ height: 56 }} padding={0}>
      <AppShell.Header className="topbar">
        <Group h="100%" px="lg" wrap="nowrap" justify="space-between">
          <Text fw={600} size="md" className="brand" data-testid="built">EMG to ankle torque</Text>
          <div className="page-switch-wrap scroll-x" ref={switchRef}>
            <SegmentedControl size="xs" value={page} onChange={go} aria-label="Page" data-testid="page-switch"
            data={[{ value: 'tuning', label: 'Hyperparameter tuning' }, { value: 'runs', label: 'Window length' }, { value: 'people', label: 'New subjects' }, { value: 'final', label: 'Final models' }, { value: 'raw', label: 'Raw torque prediction results' }]} />
          </div>
        </Group>
      </AppShell.Header>
      <AppShell.Main className="app-main" id="main-content" tabIndex={-1}>
        <div className="tab-body page-study">
          <Stack gap="lg">
            {page === 'tuning' ? <HyperparameterTab /> : page === 'people' ? <ReplicationTab /> : page === 'final' ? <FinalTab /> : page === 'raw' ? <RawTab /> : <StudyTab />}
            {/* every run on every tab trained on this one computer; shown once, next to how to reproduce a setting */}
            {page === 'runs' && (
              <SectionCard testId="machine" title="Processing capabilities">
                <MachineInfo />
              </SectionCard>
            )}
          </Stack>
        </div>
      </AppShell.Main>
    </AppShell>
  );
}
