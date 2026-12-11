import { stepKinds, type InputRole, type Step } from '@/generated/studioContracts';

const model = (kind: 'train' | 'synthesize', product: string) => ({ kind, product, operation_outputs: false });
const models: InputRole = {
  required: true, gathers: true, producers: [model('train', 'checkpoint'), model('synthesize', 'model')],
  documents: ['model', 'loaded_model'], checkpoint_sets: true,
};
const datasets: InputRole = {
  required: true, gathers: true, producers: [{ kind: 'evaluate', product: 'states', operation_outputs: true }],
  documents: [], checkpoint_sets: false,
};

/** A step's inputs as its kind's record states them, and an Analyze's `model` and `states` as the catalog does. */
export function testInputRole(step: Step, role: string): InputRole | undefined {
  if (step.kind === 'analyze') return role === 'model' ? models : role === 'states' ? datasets : undefined;
  return stepKinds[step.kind].inputs[role];
}
