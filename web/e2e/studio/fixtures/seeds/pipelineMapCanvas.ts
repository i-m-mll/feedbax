import { canonical, seed, stepOf, thaw } from './registry';

/**
 * The managed project with its Train swept over seeds 1, 2 and 3 (values `first`, `second`, `third`), its successor
 * reading the first and third, and an unrelated copy of the Train.
 */
export const pipelineMapCanvasSeeds = seed('pipeline-map-canvas-seeds', {
  bases: () => [canonical('managed-files')],
  files: ([managed]) => {
    const files = thaw(managed!);
    const unrelated = { ...structuredClone(files.find((file) => file.id === 'train')!), id: 'unrelated' };
    const train = stepOf(files, 'train');
    if (!('inline' in train.base)) throw new Error('The managed Train is not inline');
    train.base.inline.seed = 0;
    train.sweep = { axes: { seed: { values: Object.fromEntries(['first', 'second', 'third'].map((key, index) =>
      [key, { label: String(index + 1), patches: { seed: { value: index + 1 } } }])) } } };
    const { checkpoint } = stepOf(files, 'successor').inputs ?? {};
    if (!checkpoint || Array.isArray(checkpoint) || !('step' in checkpoint)) throw new Error('The successor reads no checkpoint');
    checkpoint.where = { rule: 'seed=first,third' };
    return [...files, unrelated];
  },
});
