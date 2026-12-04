import { setDocumentSchemaId, type NamedFileCreation, type SetDocument } from '../../../../src/generated/studioContracts';
import { canonical, payloadOf, rootDocument, seed, stepOf, thaw } from './registry';

/**
 * The hold campaign's Model read by two Trains: Kicked training uses Kicks in its trials, Weighted (Nominal 1, the
 * Command pulse family 1, None 5), and Swept training uses Kicks across runs. Kicks holds a plain entry, Nominal, and
 * a family of four, Command pulse, over `axis` and `sign`. A second Set, Spare, of two plain entries, neither uses.
 */
export const setViewSteps = seed('set-view-steps', {
  bases: () => [canonical('hold-campaign-files')],
  files: ([campaign]) => {
    const files = thaw(campaign!);
    const { pulse } = payloadOf(files, 'command-kicks', setDocumentSchemaId).entries;
    const kicks: SetDocument = { entries: { still: { label: 'Nominal' }, pulse: pulse! } };
    const kept = files.filter(({ id }) => id !== 'command-kicks' && id !== 'kick-check');
    const kicked = stepOf(kept, 'train');
    kicked.set_fields = { kicks: { axis: { set: 'kicks' }, sampling: { kind: 'weighted', weights: { still: 1, pulse: 1 }, none: 5 } } };
    const { set_fields: _, ...plain } = structuredClone(kicked);
    const swept: NamedFileCreation = {
      kind: 'step', id: 'swept', step: { ...plain, label: 'Swept training', sweep: { axes: { kick: { set: 'kicks' } } } },
    };
    return [
      ...kept, swept,
      rootDocument('kicks', setDocumentSchemaId, 'Kicks', kicks),
      rootDocument('spare', setDocumentSchemaId, 'Spare', { entries: { light: { label: 'Light' }, heavy: { label: 'Heavy' } } }),
    ];
  },
});
