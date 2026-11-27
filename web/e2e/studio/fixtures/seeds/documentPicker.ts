import type { JsonValue, NamedFileCreation } from '../../../../src/generated/studioContracts';
import { canonical, seed, stepOf, thaw } from './registry';

const trainingKeys = ['method', 'settings', 'training_config'] as const;

function inlineOf(files: readonly NamedFileCreation[], step: string) {
  const { base } = stepOf(files, step);
  if (!('inline' in base)) throw new Error(`The history seed's ${step} binds its documents inline`);
  return base.inline;
}

/**
 * The history project, whose Train steps `train` and `sibling` read their method, settings and training config from one
 * Training document `training`; with `continued`, a step `train-2` continues `train`.
 */
export const sharedTraining = seed<[continued: boolean]>('document-picker-shared-training', {
  bases: () => [canonical('history-files')],
  files: ([history], continued) => {
    const files = thaw(history!);
    const inline = inlineOf(files, 'train');
    const training: NamedFileCreation = { kind: 'document', id: 'training', document: {
      schema: 'feedbax.spec.training_document', label: 'Training',
      payload: Object.fromEntries(trainingKeys.map((key) => [key, inline[key]!])),
    } };
    for (const step of ['train', 'sibling']) {
      const shared = inlineOf(files, step);
      for (const key of trainingKeys) shared[key] = { document: 'training', pointer: `/${key}` };
    }
    const continuation: NamedFileCreation = { kind: 'step', id: 'train-2', step: { kind: 'train', label: 'Train 2', base: { step: 'train' } } };
    return [training, ...files, ...continued ? [continuation] : []];
  },
  samples: [[false], [true]],
});

/** The history project with `sibling`'s Objective reference naming a document `missing` that the project lacks. */
export const danglingObjective = seed('document-picker-dangling-objective', {
  bases: () => [canonical('history-files')],
  files: ([history]) => {
    const files = thaw(history!);
    const documents = inlineOf(files, 'sibling').trial_documents as Record<string, JsonValue>;
    documents.objective = { document: 'missing' };
    return files;
  },
});
