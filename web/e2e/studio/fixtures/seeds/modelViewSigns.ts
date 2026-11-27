import { modelDocumentSchemaId } from '../../../../src/generated/studioContracts';
import { canonical, payloadOf, seed, thaw } from './registry';

/** The ordinary project with a delay on a wire from a component, whose start value is that wire's source. */
export const modelViewDelayStart = seed('model-view-delay-start', {
  bases: () => [canonical('ordinary-files', '2')],
  files: ([ordinary]) => {
    const files = thaw(ordinary!);
    const wires = payloadOf(files, 'point-mass', modelDocumentSchemaId).interior.wires!;
    const wire = Object.values(wires).find((item) => item.source.owner === 'component')!;
    wire.attachments = { start: { kind: 'delay', delay: '1 st', initial_source: { kind: 'wire', source: wire.source } } };
    return files;
  },
});
