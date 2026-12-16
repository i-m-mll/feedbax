import { expect, it } from 'vitest';
import type { StudioRunDetail, VersionNotice } from '@/generated/studioContracts';
import { savedRunId } from './planShares';
import { withRunDetails, type RunDetail, type ShownPlan } from './shownPlan';

const plan: ShownPlan = { revision: 'a'.repeat(64), rows: [] };
const details = (...read: RunDetail[]) => new Map(read.map((detail) => [savedRunId(detail.run.key), detail]));
const run = (row: string, job_id: string, notice: number): StudioRunDetail =>
  ({ key: { variant: 'default', step: 'train', row }, notices: [{ job_id, notice }] });

// Catches a notice built again for each result, and a result that takes the notice another reply states at its index.
it('gives the results that name one notice the same object, each from the reply that stated it', () => {
  const [changed, untraced]: VersionNotice[] = [{ environment: [{ distribution: 'jax', before: '1', after: '2' }] }, { traced: false }];
  const first = [changed, untraced];
  const { notices } = withRunDetails(plan, details(
    { run: run('a', 'job-a', 0), notices: first }, { run: run('b', 'job-b', 0), notices: first },
    { run: run('c', 'job-c', 1), notices: first }, { run: run('d', 'job-d', 0), notices: [untraced] },
  ));
  expect(notices?.get('job-a')).toBe(changed);
  expect(notices?.get('job-b')).toBe(changed);
  expect(notices?.get('job-c')).toBe(untraced);
  expect(notices?.get('job-d')).toBe(untraced);
});
