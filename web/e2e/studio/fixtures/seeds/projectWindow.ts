import type { NamedFileCreation } from '../../../../src/generated/studioContracts';
import {
  blankStoredTask, modelDocumentSchemaId, objectiveDocumentSchemaId, taskDocumentSchemaId,
} from '../../../../src/generated/studioContracts';
import { canonical, python, rootDocument, seed, thaw } from './registry';

const sceneFiles = python('tests.fixtures.scene_geometry', 'files');

/** The ordinary project's Train, the fourth file, with an inline base. */
function ordinaryTrain(files: readonly NamedFileCreation[]) {
  const train = files[3];
  if (train?.kind !== 'step' || !('inline' in train.step.base)) throw new Error('The ordinary project has no inline Train fourth');
  return { train, inline: train.step.base.inline };
}

/** The ordinary project's last file, its Train step. */
function lastTrain(files: NamedFileCreation[]) {
  const train = files.at(-1);
  if (train?.kind !== 'step') throw new Error('The ordinary project does not end with its Train');
  return train.step;
}

/** The ordinary project's Train swept over two seeds with long labels, so its Runs table overflows a narrow slot. */
export const longReplicateNames = seed('project-window-long-replicate-names', {
  bases: () => [canonical('ordinary-files', '2')],
  files: ([ordinary]) => {
    const files = thaw(ordinary!);
    lastTrain(files).sweep = { axes: { seed: { values: {
      a: { label: 'DeterministicLongNameForFirstReplicate', patches: { seed: { op: 'add', value: 7 } } },
      b: { label: 'DeterministicLongNameForSecondReplicate', patches: { seed: { op: 'add', value: 9 } } },
    } } } };
    return files;
  },
});

/** The ordinary project swept over two learning rates, with an exception for the first rate the Service refuses. */
export const refusedException = seed('project-window-refused-exception', {
  bases: () => [canonical('ordinary-files', '2', '0.001', '0.01')],
  files: ([ordinary]) => {
    const files = thaw(ordinary!);
    const { sweep } = lastTrain(files);
    if (!sweep) throw new Error('The ordinary project\'s Train is not swept');
    sweep.exceptions = { broken: {
      where: { rows: ['rate=rate-0'] },
      patches: { 'trial_documents.objective.terms.0.enabled': { value: true, op: 'replace' } },
    } };
    return files;
  },
});

const blankTask = rootDocument('task', taskDocumentSchemaId, 'Task', blankStoredTask);
/** A Task whose target has a place, which a Scene of its trials draws. */
const targetTask = rootDocument('task', taskDocumentSchemaId, 'Task', {
  ...blankStoredTask,
  variables: { target: {
    label: 'target',
    type: { base: 'real', shape: [2], dimensions: { length: 1 }, space: 'point' },
    value: '[0.3 m, 0.2 m]',
  } },
});
const blankObjective = rootDocument('objective', objectiveDocumentSchemaId, 'Objective', { id: 'objective' });

/** A Model with no ports and no interior, labelled `label`. */
const emptyModel = (id: string, label: string) =>
  rootDocument(id, modelDocumentSchemaId, label, { step_seconds: '0.01 s', ports: {}, interior: {} });

/** Trains, copies of the ordinary Train, each reading Model `model` with the project's Task and the blank Objective. */
function trainsOf(ordinary: readonly NamedFileCreation[], steps: readonly (readonly [id: string, label: string, model: string])[]) {
  const { train, inline } = ordinaryTrain(ordinary);
  return steps.map(([id, label, model]): NamedFileCreation => ({ ...train, id, step: { ...train.step, label, base: { inline: {
    ...inline, trial_documents: { model: { document: model }, task: { document: 'task' }, objective: { document: 'objective' } },
  } } } }));
}

/** The scene geometry Models, an empty Model, a Task with a target, Trains of each, a Train with no Task, and a Train based on nothing. */
export const sceneModels = seed('project-window-scene-models', {
  bases: () => [sceneFiles, canonical('ordinary-files', '2')],
  files: ([scene, ordinary]) => {
    const [single, chain] = thaw(scene!);
    if (single?.kind !== 'document' || chain?.kind !== 'document') throw new Error('The scene geometry has no two Models');
    return [
      single, chain, targetTask, blankObjective, emptyModel('empty-model', 'Empty Model'),
      ...trainsOf(thaw(ordinary!), [['train', 'Train', 'chain'], ['single', 'Single', 'single'], ['empty', 'Empty', 'empty-model']]),
      { kind: 'step', id: 'broken', step: { kind: 'train', label: 'Broken', base: { inline: { trial_documents: {
        model: { document: 'empty-model' }, task: { document: 'task' }, objective: { document: 'objective' },
      } } } } },
      { kind: 'step', id: 'rowless', step: { kind: 'train', label: 'Rowless', base: { document: 'absent-base' } } },
    ];
  },
});

/** A planar Model and a Model with no geometry, each trained. */
export const planarAndFlat = seed('project-window-planar-and-flat', {
  bases: () => [sceneFiles, canonical('ordinary-files', '2')],
  files: ([scene, ordinary]) => {
    const [planar] = thaw(scene!);
    if (planar?.kind !== 'document') throw new Error('The scene geometry has no Model');
    return [
      planar, emptyModel('flat-model', 'Flat Model'), blankTask, blankObjective,
      ...trainsOf(thaw(ordinary!), [['planar', 'Planar', planar.id], ['flat', 'Flat', 'flat-model']]),
    ];
  },
});
