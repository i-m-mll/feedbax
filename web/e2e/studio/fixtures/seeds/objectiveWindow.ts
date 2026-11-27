import { objectivesOf } from './objectiveTerms';
import { canonical, seed, thaw } from './registry';

/** The delayed-reaches project whose Objectives gain a term `pulse` measuring the target's squared norm. */
export const objectiveWindowPulse = seed('objective-window-pulse', {
  bases: () => [canonical('delayed-reaches-files')],
  files: ([delayed]) => {
    const files = thaw(delayed!);
    for (const objective of objectivesOf(files)) {
      objective.terms = { ...objective.terms, pulse: {
        label: 'pulse', measure: 'sqnorm(target_pos)', measure_type: { base: 'real', dimensions: { length: 2 } },
      } };
    }
    return files;
  },
});
