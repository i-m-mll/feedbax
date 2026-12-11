import {
  commandProjectMember, createProjectFiles, nameProjectMember, createProjectFolder, editModel, openProjectFolder, patchProjectFolder, readProjectFiles, readProjectFolder,
  readProjectMembers, renameProjectFolder, replayProjectHistory,
  undoModel, writeProjectPresentation,
} from '@/api/projectFolders';
import type { PresentationDocument, StudioProjectOpened } from '@/generated/studioContracts';
import { watchProjectFolder } from '@/jobs/watchProjectFolder';
import { ProjectEditController } from './projectEditController';

export async function openProjectEditor(projectId: string, signal?: AbortSignal) {
  return bindProjectEditor(await openProjectFolder(projectId, signal), signal);
}

export async function newProjectEditor(name: string, signal?: AbortSignal) {
  const created = await createProjectFolder({ name }, signal);
  return openProjectEditor(created.snapshot.project_id, signal);
}

export function bindProjectEditor(initial: StudioProjectOpened, signal?: AbortSignal) {
  signal?.throwIfAborted();
  const { project_id: projectId } = initial.snapshot;
  const editor = new ProjectEditController(initial, {
    read: readProjectFolder, readMembers: readProjectMembers, readFiles: readProjectFiles, write: patchProjectFolder, rename: renameProjectFolder, create: createProjectFiles,
    replay: replayProjectHistory, memberCommand: commandProjectMember, nameMember: nameProjectMember, editModel, undoModel,
  });
  let unwatch: () => void;
  try {
    unwatch = watchProjectFolder(projectId, initial.cursor, {
      readAgain: () => editor.readAgain(),
      documents: (change, frame) => editor.documentsChanged(change, frame),
      projectReadAgain: () => editor.projectReadAgain(),
      planChanged: () => editor.planChanged(),
      planStep: (event) => editor.planStep(event),
      planStepChecked: (event) => editor.planStepChecked(event),
      planCheckFailed: (event) => editor.planCheckFailed(event),
    });
  } catch (error) {
    editor.dispose();
    throw error;
  }
  let closed = false;
  const close = () => {
    if (closed) return;
    closed = true;
    signal?.removeEventListener('abort', close);
    unwatch();
    editor.dispose();
  };
  signal?.addEventListener('abort', close, { once: true });
  return {
    editor,
    close,
    async savePresentation(presentation: PresentationDocument, writeSignal?: AbortSignal) {
      if (closed) throw new Error('The project editor is closed.');
      const { saved, outside } = editor.getSnapshot();
      const result = await writeProjectPresentation(projectId, {
        revision: (outside ?? saved).presentation_revision,
        presentation,
      }, writeSignal);
      void editor.presentationSaved(result).catch(() => {});
      return result;
    },
  };
}
