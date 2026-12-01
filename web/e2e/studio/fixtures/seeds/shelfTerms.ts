import { objectivesOf } from './objectiveTerms';
import { canonical, seed, thaw } from './registry';

const measure = 'sqnorm(target_pos)';
const squared = { base: 'real', dimensions: { length: 2 } } as const;
const epochs = (...ids: string[]) => ({ spans: ids.map((epoch) => ({ kind: 'epoch' as const, epoch })) });

/** The delayed-reaches project whose Objectives gain terms reach (move, hold), held (hold), off, and untyped (move). */
export const shelfTermsFour = seed('shelf-terms-four', {
  bases: () => [canonical('delayed-reaches-files')],
  files: ([delayed]) => {
    const files = thaw(delayed!);
    for (const objective of objectivesOf(files)) {
      objective.terms = { ...objective.terms,
        reach: { label: 'reach', measure, measure_type: squared, window: epochs('move', 'hold') },
        held: { label: 'held', measure, measure_type: squared, window: epochs('hold') },
        off: { label: 'off', measure, measure_type: squared, enabled: false },
        untyped: { label: 'untyped', measure, window: epochs('move') },
      };
    }
    return files;
  },
});

/** The delayed-reaches project whose Objectives gain a term with a label longer than the scrubber's default inset. */
export const shelfTermLongLabel = seed('shelf-term-long-label', {
  bases: () => [canonical('delayed-reaches-files')],
  files: ([delayed]) => {
    const files = thaw(delayed!);
    for (const objective of objectivesOf(files)) {
      objective.terms = { ...objective.terms,
        steady: { label: 'stationary hand velocity', measure, measure_type: squared, window: epochs('hold') },
      };
    }
    return files;
  },
});
