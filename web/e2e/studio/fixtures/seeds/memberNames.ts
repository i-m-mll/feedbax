import { analysisDocumentSchemaId, objectiveDocumentSchemaId } from '../../../../src/generated/studioContracts';
import { canonical, payloadOf, rootDocument, seed, stepOf, thaw } from './registry';

/** The history project with its sibling labelled `Reach sibling` and a Train `Broken reach` that names only its Trial documents. */
export const labelledHistory = seed('member-names-labelled-history', {
  bases: () => [canonical('history-files')],
  files: ([history]) => {
    const files = thaw(history!);
    stepOf(files, 'sibling').label = 'Reach sibling';
    const train = stepOf(files, 'train');
    if (train.kind !== 'train' || !('inline' in train.base)) throw new Error('The history Train is not inline');
    return [...files, { kind: 'step', id: 'broken_reach', step: { kind: 'train', label: 'Broken reach', base: { inline: {
      trial_documents: train.base.inline.trial_documents,
    } } } }];
  },
});

/**
 * The ordinary project with an Objective term `Target size` on the target position, an Evaluate `evaluate` of its Train,
 * and an Analyze `analyze` whose operation `Align` reads the target position.
 */
export const signalReaders = seed('member-names-signal-readers', {
  bases: () => [canonical('ordinary-files', '2')],
  files: ([ordinary]) => {
    const files = thaw(ordinary!);
    (payloadOf(files, 'simple-reaches-objective', objectiveDocumentSchemaId).terms ??= {})['target-size'] = {
      label: 'Target size', measure: 'sqnorm(target_pos)', measure_type: { base: 'real', dimensions: { length: 2 } },
    };
    return [
      ...files,
      rootDocument('alignment-analysis', analysisDocumentSchemaId, 'Alignment', {
        inputs: { states: { kind: 'dataset' } },
        operations: { align: {
          label: 'Align', operation: 'feedbax.aligned_velocity',
          inputs: { states: { input: 'states' } },
          params: { target: '/v1/task/output/target_pos' },
        } },
      }),
      { kind: 'step', id: 'evaluate', step: {
        kind: 'evaluate', label: 'Evaluation', base: { inline: {
          evaluation_type: 'feedbax.rollout',
          params: { seed: 731, trial_set: { kind: 'every_condition' }, trial_policy: 'paired', variation: [] },
        } },
        inputs: { subject: { step: 'train', checkpoint: 'last' } },
      } },
      { kind: 'step', id: 'analyze', step: {
        kind: 'analyze', label: 'Analysis', base: { document: 'alignment-analysis' },
        inputs: { states: { step: 'evaluate' } },
      } },
    ];
  },
});
