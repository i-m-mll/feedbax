import type { StoredExpression } from '../../../../src/generated/studioContracts';
import { objectiveOf } from './objectiveTerms';
import { canonical, seed, thaw } from './registry';

/** The ordinary project with its Objective's first term weighted by `weight`. */
export const drawPartsWeighted = seed<[weight: StoredExpression]>('draw-parts-weighted', {
  bases: () => [canonical('ordinary-files', '2')],
  files: ([ordinary], weight) => {
    const files = thaw(ordinary!);
    const terms = objectiveOf(files).terms!;
    const [[key, term]] = Object.entries(terms);
    terms[key!] = { ...term!, weight };
    return files;
  },
  samples: [['U(0.3, 1)']],
});
