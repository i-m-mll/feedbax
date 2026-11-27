import { canonical, seed, thaw } from './registry';

/** The ordinary project with its Train's batch size `batchSize`, which bounds how many samples the clock draws. */
export const sceneTrialBatch = seed<[batchSize: number]>('scene-trial-batch', {
  bases: () => [canonical('ordinary-files', '2')],
  files: ([ordinary], batchSize) => thaw(ordinary!).map((file) => {
    if (file.kind !== 'step' || file.step.kind !== 'train' || !('inline' in file.step.base)) return file;
    const inline = file.step.base.inline;
    const config = inline.training_config;
    const training = typeof config === 'object' && config !== null && !Array.isArray(config) ? config : {};
    return { ...file, step: { ...file.step, base: { inline: { ...inline, training_config: { ...training, batch_size: batchSize } } } } };
  }),
  samples: [[8]],
});
