import { canonical, seed, stepOf, thaw } from './registry';

/** The ordinary project with its Train's two rows, `slow` as it is and `fast` at a learning rate of 0.003. */
export const rowedTrain = seed('train-start-rowed-train', {
  bases: () => [canonical('ordinary-files', '2')],
  files: ([ordinary]) => {
    const files = thaw(ordinary!);
    stepOf(files, 'train').sweep = { rows: { slow: {}, fast: { patches: { 'settings.optimizer.learning_rate.value': { value: 0.003 } } } } };
    return files;
  },
});

/** A Train step labelled `Row based` that takes its definition from row `slow` of step `train`. */
export const rowBasedTrain = seed('train-start-row-based', {
  files: () => [{ kind: 'step', id: 'row-based', step: { kind: 'train', label: 'Row based', base: { step: 'train', row: 'slow' } } }],
});
