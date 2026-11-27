import { modelDocumentSchemaId, type StoredModelWire } from '../../../../src/generated/studioContracts';
import { canonical, payloadOf, seed, thaw } from './registry';

/** The ordinary project with the Model's task wire `target` removed and no Model inputs. */
export const unwiredTask = seed('model-keyboard-connection-unwired-task', {
  bases: () => [canonical('ordinary-files', '2')],
  files: ([ordinary]) => {
    const files = thaw(ordinary!);
    const model = payloadOf(files, 'point-mass', modelDocumentSchemaId);
    delete model.interior.wires!.target;
    model.ports.inputs = {};
    return files;
  },
});

/** The attachments the drive wire `command` carries in `timedDrive`. */
export const driveAttachments: StoredModelWire['attachments'] = {
  gain: { kind: 'intervention', operation: 'scale', operands: { factor: { kind: 'value', value: 2 } } },
};

/** The ordinary project with the Model's output in seconds and its drive wire `command` scaled by an attachment. */
export const timedDrive = seed('model-keyboard-connection-timed-drive', {
  bases: () => [canonical('ordinary-files', '2')],
  files: ([ordinary]) => {
    const files = thaw(ordinary!);
    const model = payloadOf(files, 'point-mass', modelDocumentSchemaId);
    Object.values(model.ports.outputs!)[0]!.type = { shape: [2], unit: 's' };
    model.interior.wires!.command!.attachments = structuredClone(driveAttachments);
    return files;
  },
});
