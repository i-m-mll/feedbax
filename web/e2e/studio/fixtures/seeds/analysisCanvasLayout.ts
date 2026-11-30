import { analysisDocumentSchemaId } from '../../../../src/generated/studioContracts';
import { rootDocument, seed } from './registry';

/** An Analysis `analysis` that aligns the states' velocity then summarizes it, and an Analyze step reading `baseline`. */
export const analysisCanvasLayoutAnalyze = seed('analysis-canvas-layout-analyze', {
  files: () => [
    rootDocument('analysis', analysisDocumentSchemaId, 'Analysis', {
      inputs: { states: { kind: 'dataset' } },
      operations: {
        align: {
          label: 'Align', operation: 'feedbax.aligned_velocity',
          params: {
            position: '/v1/model/state/plant/effector~1position', velocity: '/v1/model/state/plant/effector~1velocity',
            target: '/v1/task/output/target_pos',
          },
          inputs: { states: { input: 'states' } },
        },
        summarize: {
          label: 'Summarize', operation: 'feedbax.summarize', params: { variable: 'parallel_velocity', over: ['trial'], ddof: 1 },
          inputs: { dataset: { element: 'align', product: 'velocity' } },
        },
      },
    }),
    { kind: 'step', id: 'analyze', step: { kind: 'analyze', label: 'Analyze', base: { document: 'analysis' }, inputs: { states: { step: 'baseline' } } } },
  ],
});
