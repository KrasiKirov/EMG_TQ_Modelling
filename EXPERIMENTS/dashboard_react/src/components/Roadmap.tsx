import { List, Text } from '@mantine/core';
import { TabLink } from './TabLink';

/** the study in three tabs, one line each; the numbers are on each tab */
export function Roadmap() {
  return (
    <>
      <List type="ordered" size="sm" c="dimmed" spacing={2} data-testid="roadmap">
        <List.Item><b>Hyperparameter tuning</b>: the reset window's and the carried model's hyperparameters, tuned on session 1.</List.Item>
        <List.Item><b><TabLink to="runs" /></b>: which window length is best, on session-1 validation and then on session 2.</List.Item>
        <List.Item><b><TabLink to="people" /></b>: the carried 2 s model and the 0.5 s reset window on the 2 new subjects.</List.Item>
      </List>
      <Text size="sm" c="dimmed" mt={6}>
        <b><TabLink to="raw" /></b> shows predicted and measured torque at every position.
      </Text>
    </>
  );
}
