import { python, seed, thaw } from './registry';

type Axes = Readonly<Record<string, { readonly path: string; readonly values: readonly number[] }>>;

/** The evaluation walkthrough with its Train, the last file, swept over `axes` from seed 0. */
export const sweptWalkthrough = seed<[axes: Axes]>('rule-field-swept-walkthrough', {
  bases: () => [python('web.e2e.studio.fixtures.canonical_evaluate', 'walkthrough-files')],
  files: ([walkthrough], axes) => {
    const files = thaw(walkthrough!);
    const train = files.at(-1);
    if (train?.kind !== 'step' || !('inline' in train.step.base)) throw new Error('The walkthrough does not end with an inline Train');
    train.step.base.inline.seed = 0;
    train.step.sweep = { axes: Object.fromEntries(Object.entries(axes).map(([key, { path, values }]) => [key, { path, values: [...values] }])) };
    return files;
  },
  samples: [
    [{ seed: { path: 'seed', values: [0, 1, 2, 3] } }],
    [{ seed: { path: 'seed', values: [0, 1] }, batches: { path: 'training_config.n_batches', values: [2, 3] } }],
  ],
});
