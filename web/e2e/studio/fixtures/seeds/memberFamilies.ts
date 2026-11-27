import { objectiveDocumentSchemaId, setDocumentSchemaId, taskDocumentSchemaId } from '../../../../src/generated/studioContracts';
import { canonical, payloadOf, rootDocument, seed, stepOf, thaw } from './registry';

/**
 * The ordinary project with its Objective's one term a family named Reach effort over `k` from 0 to 5, and its Task's
 * validation trials one family over a text rule (`direction`) and a rule of named values (`side`).
 */
export const memberFamiliesTermsAndTrials = seed('member-families-terms-and-trials', {
  bases: () => [canonical('ordinary-files', '2')],
  files: ([ordinary]) => {
    const files = thaw(ordinary!);
    const objective = payloadOf(files, 'simple-reaches-objective', objectiveDocumentSchemaId);
    const [term] = Object.values(objective.terms ?? {});
    objective.terms = { 'effort-k': { ...term!, label: 'Reach effort', over: { k: '0..5' }, weight: 'k + 1' } };
    payloadOf(files, 'simple-reaches-task', taskDocumentSchemaId).validation_trials = { 'reach-grid': {
      label: 'Reach {direction} {side}',
      over: { direction: '0..3', side: { side_neg: { value: -1, label: 'Left' }, side_pos: { value: 1, label: 'Right' } } },
      variables: { start: '[0.1 * side, -0.05]', target: '[0.1 * side + 0.1 * direction, 0.2]' },
    } };
    return files;
  },
});

/** The delayed-reaches files with a Set of a Light entry and a family of three loads, which the Train sweeps. */
export const memberFamiliesLoads = seed('member-families-loads', {
  bases: () => [canonical('delayed-reaches-files')],
  files: ([reaches]) => {
    const files = thaw(reaches!);
    stepOf(files, 'train').sweep = { axes: { load: { set: 'loads' } } };
    return [...files, rootDocument('loads', setDocumentSchemaId, 'Loads', {
      entries: { light: { label: 'Light' }, loaded: { label: 'Load {k}', over: { k: '1..3' } } },
    })];
  },
});
