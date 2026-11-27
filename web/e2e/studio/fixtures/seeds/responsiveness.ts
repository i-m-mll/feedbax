import {
  blankStoredTask, modelDocumentSchemaId, objectiveDocumentSchemaId, taskDocumentSchemaId, type StoredModelDocument as ModelDocument,
  type StoredTaskDocument,
} from '../../../../src/generated/studioContracts';
import { canonical, rootDocument, seed, stepOf, thaw } from './registry';

/** A Model of `cards` Sum cards, each fed by the three before it (the first by the Model's input). */
function cardsModel(cards: number): ModelDocument {
  const components: NonNullable<ModelDocument['interior']['components']> = {};
  const wires: NonNullable<ModelDocument['interior']['wires']> = {};
  for (let index = 0; index < cards; index++) {
    const component = `sum-${index}`;
    components[component] = { kind: 'leaf', label: `Signal aggregation ${index + 1}`, type: 'feedbax.Sum' };
    for (const [offset, port] of ['a', 'b', 'c'].entries()) {
      const previous = index - offset - 1;
      wires[`wire-${index}-${port}`] = {
        source: previous < 0 ? { owner: 'inputs', port: 'target' }
          : { owner: 'component', component: `sum-${previous}`, port: 'output' },
        target: { owner: 'component', component, port },
      };
    }
  }
  return {
    step_seconds: '0.01 s', ports: { inputs: { target: { label: 'reach_target', type: {} } } },
    interior: { components, wires },
  };
}

/** The ordinary project's Model replaced by `cardsModel(cards)`, with a blank Task and Objective for its Train. */
export const profileProject = seed<[cards: number]>('responsiveness-profile', {
  bases: () => [canonical('ordinary-files', '2')],
  files: ([ordinary], cards) => {
    const files = thaw(ordinary!);
    const model = files.find((file) => file.id === 'point-mass');
    if (model?.kind !== 'document') throw new Error('The ordinary project has no Model');
    const train = stepOf(files, 'train');
    if (train.kind !== 'train' || !('inline' in train.base)) throw new Error('The ordinary Train is not inline');
    const trial = train.base.inline.trial_documents;
    if (typeof trial !== 'object' || trial === null || Array.isArray(trial)) throw new Error('The ordinary Train names no Trial documents');
    trial.task = { document: 'profile-task' };
    trial.objective = { document: 'profile-objective' };
    return [
      rootDocument('point-mass', modelDocumentSchemaId, model.document.label, cardsModel(cards)),
      rootDocument('profile-task', taskDocumentSchemaId, 'Profile Task', blankStoredTask as StoredTaskDocument),
      rootDocument('profile-objective', objectiveDocumentSchemaId, 'Profile Objective', { id: 'profile-objective' }),
      files.find((file) => file.id === 'train')!,
    ];
  },
  samples: [[3]],
});
