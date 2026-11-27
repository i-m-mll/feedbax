import { objectiveOf } from './objectiveTerms';
import { canonical, seed, thaw } from './registry';

/** The ordinary project, with its Objective's one term labelled Effort and a second term, Speed, after it. */
export const objectiveWeightTwoTerms = seed('objective-weight-two-terms', {
  bases: () => [canonical('ordinary-files', '2')],
  files: ([ordinary]) => {
    const files = thaw(ordinary!);
    const objective = objectiveOf(files);
    const [[key, effort]] = Object.entries(objective.terms!);
    objective.terms = { [key!]: { ...effort!, label: 'Effort' }, speed: { ...effort!, label: 'Speed' } };
    return files;
  },
});
