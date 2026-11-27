import type { NamedFileCreation } from '../../../../src/generated/studioContracts';
import { modelDocumentSchemaId, taskDocumentSchemaId } from '../../../../src/generated/studioContracts';
import { canonical, payloadOf, seed, thaw } from './registry';

const rootsOf = (files: readonly NamedFileCreation[], schema: string) => files.flatMap((file) =>
  file.kind === 'document' && 'payload' in file.document && file.document.schema === schema ? [file.id] : []);

/** Makes every Model's plant an anchored point mass, whose start position the Model needs a Task variable for. */
function anchorPlants(files: NamedFileCreation[]) {
  const models = rootsOf(files, modelDocumentSchemaId);
  if (!models.length) throw new Error('The seed has no Model');
  for (const id of models) {
    const plant = payloadOf(files, id, modelDocumentSchemaId).interior.components?.plant;
    if (plant?.kind !== 'leaf') throw new Error(`Model ${id} has no leaf plant`);
    plant.type = 'reaching_task.AnchoredPointMass';
  }
  return files;
}

/** The ordinary project with an anchored plant and a Task that links nothing, its `start` variable labelled `origin`. */
export const unlinkedAnchoredStart = seed('task-initializes-unlinked-anchored-start', {
  bases: () => [canonical('ordinary-files', '2')],
  files: ([ordinary]) => {
    const files = anchorPlants(thaw(ordinary!));
    const tasks = rootsOf(files, taskDocumentSchemaId);
    if (!tasks.length) throw new Error('The seed has no Task');
    for (const id of tasks) {
      const task = payloadOf(files, id, taskDocumentSchemaId);
      delete task.links;
      task.variables.start!.label = 'origin';
    }
    return files;
  },
});

/** A Task linking the variable `ghost`, which it lacks, to the anchored plant's start position. */
export const ghostLinkedAnchoredStart = seed('task-initializes-ghost-linked-anchored-start', {
  bases: () => [canonical('task-link-files', 'simple-reaches', 'ghost', 'plant', 'state', 'effector/position')],
  files: ([linked]) => anchorPlants(thaw(linked!)),
});
