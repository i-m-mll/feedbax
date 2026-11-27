import { analysisDocumentSchemaId } from '../../../../src/generated/studioContracts';
import { rootDocument, seed } from './registry';

/** An empty Analysis `analysis` and an Analyze step reading `baseline` through it. */
export const slotPinAnalyze = seed('slot-pin-analyze', {
  files: () => [
    rootDocument('analysis', analysisDocumentSchemaId, 'Analysis', { inputs: { states: { kind: 'dataset' } } }),
    { kind: 'step', id: 'analyze', step: { kind: 'analyze', label: 'Analyze', base: { document: 'analysis' }, inputs: { states: { step: 'baseline' } } } },
  ],
});
