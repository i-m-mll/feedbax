import { canonical, seed, stepOf, thaw } from './registry';

type Axis = { readonly key: string; readonly path: string; readonly values: readonly number[] };

/** The managed project with its Train swept over `axes`, each value labelled with its number. */
export const sweptManagedTrain = seed<[axes: readonly Axis[]]>('swept-managed-train', {
  bases: () => [canonical('managed-files')],
  files: ([managed], axes) => {
    const files = thaw(managed!);
    stepOf(files, 'train').sweep = { axes: Object.fromEntries(axes.map(({ key, path, values }) => [key, {
      values: Object.fromEntries(values.map((value) => [`v${value}`, { label: String(value), patches: { [path]: { value } } }])),
    }])) };
    return files;
  },
  samples: [[[{ key: 'batch-size', path: 'training_config.batch_size', values: [2, 4] }]]],
});

/** The managed project with `count` more continuations of its Train, labelled `Continuation 1` on. */
export const managedContinuations = seed<[count: number]>('managed-continuations', {
  bases: () => [canonical('managed-files')],
  files: ([managed], count) => {
    const files = thaw(managed!);
    const train = files.find((file) => file.id === 'train')!;
    const step = stepOf(files, 'train');
    return [...files, ...Array.from({ length: count }, (_, index) =>
      ({ ...train, id: `other-${index}`, step: { ...step, label: `Continuation ${index + 1}` } }))];
  },
  samples: [[2]],
});
