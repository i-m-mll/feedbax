import { modelDocumentSchemaId } from '../../../../src/generated/studioContracts';
import { canonical, payloadOf, seed, thaw } from './registry';

/** The ordinary project with a Scale attachment, factor 2, on its Model's `decode` wire. */
export const modelSelectionScaledDecode = seed('model-selection-scaled-decode', {
  bases: () => [canonical('ordinary-files', '2')],
  files: ([ordinary]) => {
    const files = thaw(ordinary!);
    payloadOf(files, 'point-mass', modelDocumentSchemaId).interior.wires!.decode!.attachments = {
      gain: { kind: 'intervention', operation: 'scale', operands: { factor: { kind: 'value', value: 2 } } },
    };
    return files;
  },
});

/** The ordinary project with its Model's readout fed back to the cell's hidden state through a delay of 5 steps. */
export const modelSelectionDelayedFeedback = seed('model-selection-delayed-feedback', {
  bases: () => [canonical('ordinary-files', '2')],
  files: ([ordinary]) => {
    const files = thaw(ordinary!);
    const { components, wires } = payloadOf(files, 'point-mass', modelDocumentSchemaId).interior;
    for (const [id, field] of [['cell', 'hidden_size'], ['readout', 'input_size']] as const) {
      const leaf = components![id]!;
      if (leaf.kind === 'leaf') leaf.fields = { ...leaf.fields, [field]: 2 };
    }
    wires!.feedback = {
      source: { owner: 'component', component: 'readout', port: 'output' },
      target: { owner: 'component', component: 'cell', port: 'hidden' },
      attachments: { lag: { kind: 'delay', delay: '5 st' } },
    };
    return files;
  },
});
