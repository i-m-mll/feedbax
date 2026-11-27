import { taskDocumentSchemaId } from '../../../../src/generated/studioContracts';
import { canonical, payloadOf, rootDocument, seed, thaw } from './registry';

/** The ordinary project and a copy of its Task, labelled Untargeted, without the `target_pos` signal. */
export const taskPickerUntargeted = seed('task-picker-untargeted', {
  bases: () => [canonical('ordinary-files', '2')],
  files: ([ordinary]) => {
    const files = thaw(ordinary!);
    const { target_pos: _, ...signals } = payloadOf(files, 'simple-reaches-task', taskDocumentSchemaId).signals ?? {};
    const untargeted = { ...structuredClone(payloadOf(files, 'simple-reaches-task', taskDocumentSchemaId)), id: 'untargeted', signals };
    return [...files, rootDocument('untargeted', taskDocumentSchemaId, 'Untargeted', untargeted)];
  },
});
