import { setDocumentSchemaId } from '../../../../src/generated/studioContracts';
import { canonical, rootDocument, seed, stepOf, thaw } from './registry';

/** The delayed-reaches files with a Set of three entries, Light, Mid and Heavy, which the Train sweeps. */
export const setFieldLoads = seed('set-field-loads', {
  bases: () => [canonical('delayed-reaches-files')],
  files: ([reaches]) => {
    const files = thaw(reaches!);
    stepOf(files, 'train').sweep = { axes: { load: { set: 'loads' } } };
    return [...files, rootDocument('loads', setDocumentSchemaId, 'Loads', {
      entries: { light: { label: 'Light' }, mid: { label: 'Mid' }, heavy: { label: 'Heavy' } },
    })];
  },
});

/** The ordinary project, its Train swept over seeds 0 and 1, with a Set of two entries, Light and Heavy, it does not use. */
export const seedsAndLoads = seed('set-field-seeds-and-loads', {
  bases: () => [canonical('ordinary-files', '2')],
  files: ([ordinary]) => {
    const files = thaw(ordinary!);
    const { base } = stepOf(files, 'train');
    if (!('inline' in base)) throw new Error('The seed\'s Train has no inline base');
    base.inline.seed = 0;
    stepOf(files, 'train').sweep = { axes: { seed: { path: 'seed', values: [0, 1] } } };
    return [...files, rootDocument('loads', setDocumentSchemaId, 'Loads', {
      entries: { light: { label: 'Light' }, heavy: { label: 'Heavy' } },
    })];
  },
});
