import { analysisDocumentSchemaId } from '../../../../src/generated/studioContracts';
import { rootDocument, seed } from './registry';

/**
 * An Analysis `analysis` with a dataset, a Model and a Task input and one operation over the states, and an Analyze
 * `analyze` of it reading `baseline`.
 */
export const referenceAnalysis = seed('reference-field-analysis', {
  files: () => [
    rootDocument('analysis', analysisDocumentSchemaId, 'Analysis', {
      inputs: { states: { kind: 'dataset' }, policy: { kind: 'model' }, protocol: { kind: 'task' } },
      operations: {
        align: {
          label: 'Align', operation: 'feedbax.aligned_velocity',
          params: {
            position: '/v1/model/state/plant/effector~1position', velocity: '/v1/model/state/plant/effector~1velocity',
            target: '/v1/task/output/target_pos',
          },
          inputs: { states: { input: 'states' } },
        },
      },
    }),
    { kind: 'step', id: 'analyze', step: { kind: 'analyze', label: 'Analyze', base: { document: 'analysis' }, inputs: { states: { step: 'baseline' } } } },
  ],
});
