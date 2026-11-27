import { taskDocumentSchemaId } from '../../../../src/generated/studioContracts';
import { canonical, payloadOf, seed, thaw } from './registry';

/** The delayed-reaches files with `hold` and `cue` of fixed lengths, so that three repetitions fit the trial. */
export const taskRepeatFixedEpochs = seed('task-repeat-fixed-epochs', {
  bases: () => [canonical('delayed-reaches-files')],
  files: ([reaches]) => {
    const files = thaw(reaches!);
    const task = payloadOf(files, 'delayed-reaches-task', taskDocumentSchemaId);
    const fixed = (steps: number) => ({ kind: 'length', length: `${steps} st`, max_steps: steps }) as const;
    task.epochs.hold!.end = fixed(5);
    task.epochs.cue!.end = fixed(10);
    delete task.validation_trials;
    return files;
  },
});
