import { List, Text } from '@mantine/core';
import { TabLink } from './TabLink';

/** the study in four tabs, one line each; the numbers are on each tab */
export function Roadmap() {
  return (
    <>
      <List type="ordered" size="sm" c="dimmed" spacing={2} data-testid="roadmap">
        <List.Item><b>Hyperparameter tuning</b> (this tab): each window length's network tuned on session 1.</List.Item>
        <List.Item><b><TabLink to="runs" /></b>: which window length is best, on session-1 validation and then on session 2.</List.Item>
        <List.Item><b><TabLink to="people" /></b>: both final models on the 2 new subjects.</List.Item>
        <List.Item><b><TabLink to="final" /></b>: the two head to head on all 8 people, and why both are kept.</List.Item>
      </List>
      <Text size="sm" c="dimmed" mt={6}>
        <b><TabLink to="raw" /></b> shows predicted and measured torque at every position.
      </Text>
    </>
  );
}
