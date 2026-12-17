import {
  ApiRequestError, asApiRequestError, callReceived, operationPath, requestJson, requestResponse, sentBody,
} from '@/api/request';
import {
  parseContract,
  type ModelEditRefusal,
  type OperationId,
  type StudioLoadedModelExportRequest,
  type StudioLoadedModelImportQuery,
  type StudioMemberCommand,
  type StudioPresentationWrite,
  type StudioProjectCreateFiles,
  type StudioProjectMembersRead,
  type StudioProjectPatch,
  type StudioProjectPatchBatch,
  type StudioProjectRename,
  type StudioProjectReplay,
} from '@/generated/studioContracts';

const projectsPath = '/api/projects';

function projectPath(id: string) {
  return `${projectsPath}/${encodeURIComponent(id)}`;
}

/** An answer about the folder `id`, as the service gave it, once it is of that folder. */
function ofFolder<Answer>(operation: OperationId, id: string, answer: Answer, answered: string): Answer {
  if (answered !== id) throw new ApiRequestError('response', operationPath(operation, id), 'Response project ID does not match the folder');
  return answer;
}

/** The project the service answers a window's read of `id` with. */
export async function readProjectFolder(id: string, signal: AbortSignal) {
  const opened = await callReceived('readProjectOpened', {}, { project: id, signal });
  return ofFolder('readProjectOpened', id, opened, opened.snapshot.project_id);
}

export async function renameProjectFolder(id: string, body: StudioProjectRename) {
  const members = await callReceived('renameProject', body, { project: id });
  return ofFolder('renameProject', id, members, members.project_id);
}

export async function createProjectFiles(id: string, body: StudioProjectCreateFiles) {
  const members = await callReceived('createProjectFiles', body, { project: id });
  return ofFolder('createProjectFiles', id, members, members.project_id);
}

export async function commandProjectMember(id: string, body: StudioMemberCommand) {
  const result = await callReceived('commandProjectMember', body, { project: id });
  return ofFolder('commandProjectMember', id, result, result.members.project_id);
}

export async function patchProjectFolder(id: string, body: StudioProjectPatch | StudioProjectPatchBatch) {
  const path = projectPath(id);
  const payload = 'files' in body ? sentBody('StudioProjectPatchBatch', body, path, 'PATCH') : sentBody('StudioProjectPatch', body, path, 'PATCH');
  try {
    const response = await requestJson(path, { method: 'PATCH', body: payload, writes: true, cache: 'no-store' });
    const members = parseContract('StudioProjectMembers', response);
    if (members.project_id !== id) throw new ApiRequestError('response', path, 'Response project ID does not match the folder');
    // Keep authored JSON as received, as callReceived does.
    return response as typeof members;
  } catch (error) {
    throw asApiRequestError(error, path);
  }
}

/** The members of `body.files` at `body.revision`, to merge into the snapshot of the revision before it. */
export async function readProjectMembers(id: string, body: StudioProjectMembersRead, signal: AbortSignal) {
  const members = await callReceived('readProjectMembers', body, { project: id, signal });
  return ofFolder('readProjectMembers', id, members, members.project_id);
}

export async function replayProjectHistory(id: string, body: StudioProjectReplay) {
  const members = await callReceived('replayProject', body, { project: id });
  return ofFolder('replayProject', id, members, members.project_id);
}

export async function writeProjectPresentation(id: string, body: StudioPresentationWrite) {
  const members = await callReceived('writeProjectPresentation', body, { project: id });
  return ofFolder('writeProjectPresentation', id, members, members.project_id);
}

/** Why the service refused a Model edit, on the Model element in its place, when `error` is that refusal. */
export function modelEditRefusal(error: unknown): ModelEditRefusal | undefined {
  return error instanceof ApiRequestError
    ? error.refusals.find((refusal): refusal is ModelEditRefusal => refusal.code === 'model_edit_refused') : undefined;
}

/**
 * Imports a model archive as a Loaded Model document named `query.name`, fitted to the Model `query.model`. A refusal
 * the route reports in its result (the weights do not fit, the archive is unreadable) is an outcome, not an error.
 */
export async function importLoadedModel(id: string, query: StudioLoadedModelImportQuery, archive: Blob) {
  const fields = Object.entries(parseContract('StudioLoadedModelImportQuery', query)).flatMap(([field, value]) => value == null ? [] : [[field, value]]);
  const path = `${projectPath(id)}/loaded-models/import?${new URLSearchParams(fields)}`;
  try {
    const response = await requestResponse(path, {
      method: 'POST', body: archive, writes: true, cache: 'no-store', headers: { 'Content-Type': 'application/octet-stream' },
    });
    return parseContract('StudioLoadedModelImportResult', await response.json());
  } catch (error) {
    throw asApiRequestError(error, path);
  }
}

/** The model a Train run's checkpoint holds, as an archive file and the name the service gives it. */
export async function exportLoadedModel(id: string, body: StudioLoadedModelExportRequest, signal: AbortSignal) {
  const path = `${projectPath(id)}/loaded-models/export`;
  try {
    const response = await requestResponse(path, {
      method: 'POST', body: sentBody('StudioLoadedModelExportRequest', body, path), signal, cache: 'no-store',
    });
    return { archive: await response.blob(), name: attachmentName(response.headers.get('Content-Disposition')) };
  } catch (error) {
    throw asApiRequestError(error, path);
  }
}

/** The file name a `Content-Disposition: attachment` header gives. */
export function attachmentName(disposition: string | null) {
  const encoded = disposition?.match(/filename\*=UTF-8''([^;]+)/i)?.[1];
  if (encoded) return decodeURIComponent(encoded);
  const plain = disposition?.match(/filename="?([^";]+)"?/i)?.[1];
  if (!plain) throw new Error('The export names no file.');
  return plain;
}
