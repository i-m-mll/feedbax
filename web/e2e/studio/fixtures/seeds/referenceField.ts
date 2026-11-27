import { analysisDocumentSchemaId } from '../../../../src/generated/studioContracts';
import { rootDocument, seed } from './registry';

/** An Analysis `analysis` with a dataset, a Model and a Task input, and an Analyze `analyze` of it reading `baseline`. */
export const referenceAnalysis = seed('reference-field-analysis', {
  files: () => [
    rootDocument('analysis', analysisDocumentSchemaId, 'Analysis', {
      inputs: { states: { kind: 'dataset' }, policy: { kind: 'model' }, protocol: { kind: 'task' } },
      operations: {}, views: {},
    }),
    { kind: 'step', id: 'analyze', step: { kind: 'analyze', label: 'Analyze', base: { document: 'analysis' }, inputs: { states: { step: 'baseline' } } } },
  ],
});
