import {
  commandProjectMember, createProjectFiles, nameProjectMember, createProjectFolder, editModel, openProjectFolder, patchProjectFolder, readProjectFiles, readProjectFolder,
  readProjectMembers, renameProjectFolder, replayProjectHistory,
  undoModel, writeProjectPresentation,
} from '@/api/projectFolders';
import { answerKind } from '@/api/request';
import { representedDocumentMoved } from '@/features/projectWindow/studioTitleBar';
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
  /** Whether the last read found the folder readable; undefined once the stream has told of a change not yet read. */
  let readable: boolean | undefined = true;
  const told = () => {
    readable = undefined;
    representedDocumentMoved();
  };
  const found = (now: boolean) => {
    if (readable !== undefined && readable !== now) representedDocumentMoved();
    readable = now;
  };
  const editor = new ProjectEditController(initial, {
    read: async (...request) => {
      try {
        const read = await readProjectFolder(...request);
        found(true);
        return read;
      } catch (error) {
        if (answerKind(error) === 'refused') found(false);
        throw error;
      }
    },
    readMembers: readProjectMembers, readFiles: readProjectFiles, write: patchProjectFolder, rename: renameProjectFolder, create: createProjectFiles,
    replay: replayProjectHistory, memberCommand: commandProjectMember, nameMember: nameProjectMember, editModel, undoModel,
  });
  let unwatch: () => void;
  try {
    unwatch = watchProjectFolder(projectId, initial.cursor, {
      readAgain: () => {
        told();
        return editor.readAgain();
      },
      documents: (change, frame) => {
        if (change.files.some(({ kind }) => kind === 'declaration')) representedDocumentMoved();
        editor.documentsChanged(change, frame);
      },
      projectReadAgain: () => {
        told();
        editor.projectReadAgain();
      },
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
