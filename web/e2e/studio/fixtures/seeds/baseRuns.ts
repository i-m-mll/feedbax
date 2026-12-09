import { python, seed, thaw } from './registry';

/**
 * The evaluation walkthrough with its Train swept over seeds 0 to 3 and a copy of each of those runs, and a Train `Kept`
 * based on its own runs.
 */
export const keptRuns = seed('base-runs-kept', {
  bases: () => [python('web.e2e.studio.fixtures.canonical_evaluate', 'walkthrough-files')],
  files: ([walkthrough]) => {
    const files = thaw(walkthrough!);
    const train = files.at(-1);
    if (train?.kind !== 'step' || !('inline' in train.step.base)) throw new Error('The walkthrough does not end with an inline Train');
    train.step.base.inline.seed = 0;
    train.step.sweep = { axes: { seed: { path: 'seed', values: [0, 1, 2, 3] }, copy: { optional: true, values: { copy: {} } } } };
    files.push({ kind: 'step', id: 'kept', step: { kind: 'train', label: 'Kept', base: { step: train.id } } });
    return files;
  },
});
