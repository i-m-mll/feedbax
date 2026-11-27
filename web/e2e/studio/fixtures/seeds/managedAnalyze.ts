import { analysisDocumentSchemaId } from '../../../../src/generated/studioContracts';
import { rootDocument, seed } from './registry';

/** An Analyze step `analyze` of an empty Analysis document, reading the states of the canonical Evaluate step `baseline`. */
export const managedAnalyzeSpeedLibrary = seed('managed-analyze-speed-library', {
  files: () => [
    rootDocument('analysis', analysisDocumentSchemaId, 'Analysis', { inputs: { states: { kind: 'dataset' } } }),
    { kind: 'step', id: 'analyze', step: {
      kind: 'analyze', label: 'Analyze', base: { document: 'analysis' }, inputs: { states: { step: 'baseline' } },
    } },
  ],
});
