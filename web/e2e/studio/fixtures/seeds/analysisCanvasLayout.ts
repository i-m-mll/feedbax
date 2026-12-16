import { analysisDocumentSchemaId } from '../../../../src/generated/studioContracts';
import { rootDocument, seed } from './registry';

const align = {
  label: 'Align', operation: 'feedbax.aligned_velocity',
  params: {
    position: '/v1/model/state/plant/effector~1position', velocity: '/v1/model/state/plant/effector~1velocity',
    target: '/v1/task/output/target_pos',
  },
  inputs: { states: { input: 'states' } },
};

const summarize = {
  label: 'Summarize', operation: 'feedbax.summarize', params: { variable: 'parallel_velocity', over: ['trial'], ddof: 1 },
  inputs: { dataset: { element: 'align', product: 'velocity' } },
};

/** An Analysis `analysis` that aligns the states' velocity then summarizes it, with `more` operations, and an Analyze step reading `baseline`. */
const alignAndSummarize = (more: Record<string, unknown> = {}) => [
  rootDocument('analysis', analysisDocumentSchemaId, 'Analysis', {
    inputs: { states: { kind: 'dataset' } },
    operations: {
      align,
      summarize,
      ...more,
    },
  }),
  { kind: 'step' as const, id: 'analyze', step: { kind: 'analyze' as const, label: 'Analyze', base: { document: 'analysis' }, inputs: { states: { step: 'baseline' } } } },
];

export const analysisCanvasLayoutAnalyze = seed('analysis-canvas-layout-analyze', { files: () => alignAndSummarize() });

/** The same, with a second summary `again` whose dataset is unwired. */
export const analysisGesturesAnalyze = seed('analysis-gestures-analyze', {
  files: () => alignAndSummarize({ again: { ...summarize, label: 'Again', inputs: {} } }),
});

/** The same, with a second alignment `again` whose states are not wired. */
export const analysisChoicesAnalyze = seed('analysis-choices-analyze', {
  files: () => alignAndSummarize({ again: { ...align, label: 'Again', inputs: {} } }),
});

/** An Analysis that places `reach-frame`, which aligns then summarizes, as one element reading the states. */
export const analysisCompositeAnalyze = seed('analysis-composite-analyze', {
  files: () => [
    rootDocument('reach-frame', analysisDocumentSchemaId, 'Reach frame', {
      inputs: { states: { kind: 'dataset' } },
      operations: { align, summarize },
      outputs: { summary: { element: 'summarize', product: 'summary' } },
    }),
    rootDocument('analysis', analysisDocumentSchemaId, 'Analysis', {
      inputs: { states: { kind: 'dataset' } },
      operations: { frame: { base: { document: 'reach-frame' }, inputs: { states: { input: 'states' } } } },
    }),
    { kind: 'step' as const, id: 'analyze', step: { kind: 'analyze' as const, label: 'Analyze', base: { document: 'analysis' }, inputs: { states: { step: 'baseline' } } } },
  ],
});
