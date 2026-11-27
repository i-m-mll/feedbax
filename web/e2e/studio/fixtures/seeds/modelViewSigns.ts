import { modelDocumentSchemaId } from '../../../../src/generated/studioContracts';
import { canonical, payloadOf, seed, thaw } from './registry';

/**
 * The ordinary project with two delays: one on `decode` whose start value is that wire's own source, and one on `drive`
 * whose start value is the Model input `target_pos`.
 */
export const modelViewDelayStart = seed('model-view-delay-start', {
  bases: () => [canonical('ordinary-files', '2')],
  files: ([ordinary]) => {
    const files = thaw(ordinary!);
    const wires = payloadOf(files, 'point-mass', modelDocumentSchemaId).interior.wires!;
    const { decode, drive } = wires;
    decode!.attachments = { echo: { kind: 'delay', delay: '1 st', initial_source: { kind: 'wire', source: decode!.source } } };
    drive!.attachments = {
      start: { kind: 'delay', delay: '1 st', initial_source: { kind: 'wire', source: { owner: 'inputs', port: 'target_pos' } } },
    };
    return files;
  },
});
