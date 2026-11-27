import type { NamedFileCreation } from '../../../../src/generated/studioContracts';
import { canonical, seed, stepOf, thaw } from './registry';

/** Copies of the ordinary Model, Task, Objective and Train under `<id>-…` keys, the Train as `id` reading the copies. */
function alternateModel(files: readonly NamedFileCreation[], id: string): NamedFileCreation[] {
  const copies = structuredClone(files.slice(0, 4));
  const train = stepOf(copies, 'train');
  if (train.kind !== 'train' || !('inline' in train.base)) throw new Error('The managed Train is not inline');
  train.base.inline.trial_documents = {
    model: { document: `${id}-model` }, task: { document: `${id}-task` }, objective: { document: `${id}-objective` },
  };
  const keys = [`${id}-model`, `${id}-task`, `${id}-objective`, id];
  return copies.map((file, index) => ({ ...file, id: keys[index]! }));
}

/** Trains `alpha` and `beta` copied from the managed Train, `gamma` based on `alpha`, and `other` with its own Model. */
export const sharedModelUsers = seed('project-window-keyboard-shared-model-users', {
  bases: () => [canonical('managed-files')],
  files: ([managed]) => {
    const files = thaw(managed!);
    const [model, task, objective, train] = files;
    if (train?.kind !== 'step') throw new Error('The managed project has no Train fourth');
    return [
      model!, task!, objective!,
      { ...train, id: 'alpha', step: { ...train.step, label: 'Alpha' } },
      { ...train, id: 'beta', step: { ...train.step, label: 'Beta' } },
      { kind: 'step', id: 'gamma', step: { kind: 'train', label: 'Gamma', base: { step: 'alpha' } } },
      ...alternateModel(files, 'other'),
    ];
  },
});

/** The managed project and a Train `third` with a Model, Task and Objective of its own. */
export const thirdModel = seed('project-window-keyboard-third-model', {
  bases: () => [canonical('managed-files')],
  files: ([managed]) => {
    const files = thaw(managed!);
    return [...files, ...alternateModel(files, 'third')];
  },
});
