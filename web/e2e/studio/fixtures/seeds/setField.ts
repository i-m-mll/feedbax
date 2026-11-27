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
