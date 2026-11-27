import { modelDocumentSchemaId } from '../../../../src/generated/studioContracts';
import { canonical, payloadOf, seed, thaw } from './registry';

/** The ordinary project with its Model's output in seconds, so a wire to it from the metre input states another type. */
export const modelPortTypesSecondsOutput = seed('model-port-types-seconds-output', {
  bases: () => [canonical('ordinary-files', '2')],
  files: ([ordinary]) => {
    const files = thaw(ordinary!);
    Object.values(payloadOf(files, 'point-mass', modelDocumentSchemaId).ports.outputs!)[0]!.type = { shape: [2], unit: 's' };
    return files;
  },
});

/** The delayed-reaches project with its Model's inputs and their wire removed, so its task signals are not yet wired. */
export const modelPortTypesUnwiredInputs = seed('model-port-types-unwired-inputs', {
  bases: () => [canonical('delayed-reaches-files')],
  files: ([reaches]) => {
    const files = thaw(reaches!);
    const model = payloadOf(files, 'point-mass', modelDocumentSchemaId);
    delete model.interior.wires!.target;
    model.ports.inputs = {};
    return files;
  },
});
