import {
  commandProjectMember, createProjectFiles, patchProjectFolder, readProjectFolder,
  readProjectMembers, renameProjectFolder, replayProjectHistory, writeProjectPresentation,
} from '@/api/projectFolders';
import { Answered, answerKind, call, callReceived } from '@/api/request';
import { representedDocumentMoved } from '@/features/projectWindow/studioTitleBar';
import type { PresentationDocument, StudioProjectOpened } from '@/generated/studioContracts';
import { watchProjectFolder } from '@/jobs/watchProjectFolder';
import { ProjectEditController } from './projectEditController';

export async function openProjectEditor(projectId: string, signal: AbortSignal) {
  return bindProjectEditor(await callReceived('readProjectOpened', {}, { project: projectId, signal }), signal);
}

export async function newProjectEditor(name: string, signal: AbortSignal) {
  const created = await callReceived('newProject', { name }, {});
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
    readMembers: readProjectMembers, write: patchProjectFolder, rename: renameProjectFolder, create: createProjectFiles,
    readFiles: async (project, body, signal) => {
      const read = await call('readProjectFiles', body, { project, signal });
      return read instanceof Answered ? read.refusal : read;
    },
    replay: replayProjectHistory, memberCommand: commandProjectMember,
    nameMember: (project, body, signal) => call('nameProjectMember', body, { project, signal }),
    editModel: (project, body) => callReceived('editModel', body, { project }),
    undoModel: (project, body) => callReceived('undoModel', body, { project }),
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
    async savePresentation(presentation: PresentationDocument) {
      if (closed) throw new Error('The project editor is closed.');
      const { saved, outside } = editor.getSnapshot();
      const result = await writeProjectPresentation(projectId, {
        revision: (outside ?? saved).presentation_revision,
        presentation,
      });
      void editor.presentationSaved(result).catch(() => {});
      return result;
    },
  };
}
