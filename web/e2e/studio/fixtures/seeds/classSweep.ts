import type { JsonValue } from '../../../../src/generated/studioContracts';
import { canonical, seed, stepOf, thaw } from './registry';

/** The ordinary project whose Train's Adam optimizer has `b1` 0.8. */
export const classSweepAdamB1 = seed('class-sweep-adam-b1', {
  bases: () => [canonical('ordinary-files', '2')],
  files: ([ordinary]) => {
    const files = thaw(ordinary!);
    const { base } = stepOf(files, 'train');
    if (!('inline' in base)) throw new Error('The ordinary Train is not inline');
    (base.inline.settings as { optimizer: Record<string, JsonValue> }).optimizer.b1 = 0.8;
    return files;
  },
});
