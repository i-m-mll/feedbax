import {
  blankStoredTask, modelDocumentSchemaId, objectiveDocumentSchemaId, taskDocumentSchemaId, type StoredModelDocument,
  type StoredTaskDocument,
} from '../../../../src/generated/studioContracts';
import { rootDocument, seed } from './registry';

/** A Model of `cards` sum cards, each wired from the three before it (the first from the Model's input). */
function chainedSums(cards: number): StoredModelDocument {
  const components: NonNullable<StoredModelDocument['interior']['components']> = {};
  const wires: NonNullable<StoredModelDocument['interior']['wires']> = {};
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

/** A Train over a Model of `cards` chained sum cards, a blank Task and an empty Objective. */
export const storedModelDragChain = seed<[cards: number]>('stored-model-drag-chain', {
  files: (_, cards) => [
    rootDocument('model', modelDocumentSchemaId, 'Model', chainedSums(cards)),
    rootDocument('task', taskDocumentSchemaId, 'Task', blankStoredTask as StoredTaskDocument),
    rootDocument('objective', objectiveDocumentSchemaId, 'Objective', { id: 'objective' }),
    { kind: 'step', id: 'train', step: { kind: 'train', label: 'Train', base: { inline: { trial_documents: {
      model: { document: 'model' }, task: { document: 'task' }, objective: { document: 'objective' },
    } } } } },
  ],
  samples: [[20]],
});
