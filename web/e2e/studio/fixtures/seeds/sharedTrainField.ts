import type { NamedFileCreation } from '../../../../src/generated/studioContracts';
import { canonical, seed, stepOf, thaw } from './registry';

/** The inline Train base of `files`, for an edit of what the step itself authors. */
function inlineTrain(files: NamedFileCreation[]) {
  const { base } = stepOf(files, 'train');
  if (!('inline' in base)) throw new Error('The seed\'s Train has no inline base');
  return base.inline;
}

/** The ordinary project, its Train authoring Grad Clip so that Train offers the setting. */
export const authoredGradClip = seed('shared-train-field-grad-clip', {
  bases: () => [canonical('ordinary-files', '2')],
  files: ([ordinary]) => {
    const files = thaw(ordinary!);
    const { settings } = inlineTrain(files);
    if (typeof settings !== 'object' || settings === null || Array.isArray(settings)) throw new Error('The seed\'s Train has no settings');
    settings.grad_clip = 1;
    return files;
  },
});

/** The ordinary project's Train swept over four seeds and two batch counts. */
export const seedsByBatches = seed('shared-train-field-seeds-by-batches', {
  bases: () => [canonical('ordinary-files', '2')],
  files: ([ordinary]) => {
    const files = thaw(ordinary!);
    inlineTrain(files).seed = 0;
    stepOf(files, 'train').sweep = { axes: {
      seed: { path: 'seed', values: [0, 1, 2, 3] },
      'n-batches': { path: 'training_config.n_batches', values: [1, 2] },
    } };
    return files;
  },
});

/** The ordinary project, its Train's stored Adam optimizer holding a B1 that is not a number. */
export const invalidOptimizerB1 = seed('shared-train-field-invalid-b1', {
  bases: () => [canonical('ordinary-files', '2')],
  files: ([ordinary]) => {
    const files = thaw(ordinary!);
    const { settings } = inlineTrain(files);
    if (typeof settings !== 'object' || settings === null || Array.isArray(settings)) throw new Error('The seed\'s Train has no settings');
    settings.optimizer = { type: 'adam', b1: 'text' };
    return files;
  },
});
