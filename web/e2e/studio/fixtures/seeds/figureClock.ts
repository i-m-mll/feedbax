import { analysisDocumentSchemaId } from '../../../../src/generated/studioContracts';
import { rootDocument, seed } from './registry';

const velocity = '/v1/model/state/plant/effector~1velocity';

/** An Analyze drawing Speed by trial from the evaluation project's `baseline` step. */
export const speedByTrial = seed('figure-clock-speed-by-trial', {
  files: () => [
    rootDocument('analysis', analysisDocumentSchemaId, 'Analysis', {
      inputs: { states: { kind: 'dataset' } },
      operations: { speed: {
        label: 'Speed', operation: 'feedbax.trial_speed', params: { velocity }, inputs: { states: { input: 'states' } },
      } },
      views: { profile: {
        label: 'Profile', figure: { template: 'feedbax.SpeedByTrial' }, inputs: { speed: { element: 'speed', product: 'speed' } },
      } },
    }),
    { kind: 'step', id: 'analyze', step: {
      label: 'Analyze', kind: 'analyze', base: { document: 'analysis' }, inputs: { states: { step: 'baseline' } },
    } },
  ],
});
