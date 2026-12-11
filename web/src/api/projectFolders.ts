import { ApiRequestError, asApiRequestError, requestJson, requestResponse, sentBody } from '@/api/request';
import {
  parseContract,
  type ContractTypeMap,
  type EvaluateModelRequest,
  type ModelAttachmentDefaultsRequest,
  type ModelConnectionReviewRequest,
  type ModelEditRequest,
  type ModelFieldRequest,
  type ModelProjectionRequest,
  type ModelUndoRequest,
  type StudioAuthoredFiles,
  type StudioAuthoredFilesRead,
  type FileRevisionUnavailable,
  type ModelEditRefusal,
  type StudioLoadedModelExportRequest,
  type StudioLoadedModelImportQuery,
  type StudioMemberCommand,
  type StudioMemberNameRequest,
  type StudioPresentationWrite,
  type StudioProjectCreateFiles,
  type StudioProjectMembersRead,
  type StudioProjectNew,
  type StudioProjectPatch,
  type StudioProjectPatchBatch,
  type StudioProjectRename,
  type StudioProjectReplay,
} from '@/generated/studioContracts';

const projectsPath = '/api/projects';

function projectPath(id: string) {
  return `${projectsPath}/${encodeURIComponent(id)}`;
}

async function readFolder<K extends 'StudioProjectSnapshot' | 'StudioProjectMembers' | 'StudioProjectDocument' | 'StudioProjectOpened'>(
  contract: K, id: string | undefined, path: string, options: RequestInit,
): Promise<ContractTypeMap[K]> {
  try {
    const response = await requestJson(path, { ...options, cache: 'no-store' });
    const actualId = contract === 'StudioProjectSnapshot' || contract === 'StudioProjectMembers'
      ? parseContract(contract as 'StudioProjectSnapshot' | 'StudioProjectMembers', response).project_id
      : parseContract(contract as 'StudioProjectDocument' | 'StudioProjectOpened', response).snapshot.project_id;
    if (id !== undefined && actualId !== id) throw new Error('Response project ID does not match the folder');
    // Keep authored JSON as received. Zod's reconstructed records can discard own keys such as "__proto__".
    return response as ContractTypeMap[K];
  } catch (error) {
    throw asApiRequestError(error, path);
  }
}

export async function listProjectFolders(signal?: AbortSignal) {
  try {
    return parseContract('StudioProjectList', await requestJson(projectsPath, { signal, cache: 'no-store' }));
  } catch (error) {
    throw asApiRequestError(error, projectsPath);
  }
}

export async function listProjectExamples(signal?: AbortSignal) {
  const path = `${projectsPath}/examples`;
  try {
    return parseContract('StudioProjectExamples', await requestJson(path, { signal, cache: 'no-store' })).examples;
  } catch (error) {
    throw asApiRequestError(error, path);
  }
}

/** Deletes the project folder of the listed `id`. */
export async function deleteProjectFolder(id: string, signal?: AbortSignal) {
  const path = projectPath(id);
  try {
    await requestResponse(path, { method: 'DELETE', signal });
  } catch (error) {
    throw asApiRequestError(error, path);
  }
}

/** Show the system's folder dialog; the chosen folder's project window, or undefined when the owner cancelled. */
export async function openFolderInPlace(signal?: AbortSignal) {
  const path = `${projectsPath}/open-folder`;
  try {
    const response = await requestResponse(path, { method: 'POST', signal });
    if (response.status === 204) return undefined;
    return parseContract('StudioOpenedFolder', await response.json()).location;
  } catch (error) {
    throw asApiRequestError(error, path);
  }
}

/** Stop listing a folder opened in place; the folder is untouched. */
export async function removeFromList(id: string, signal?: AbortSignal) {
  const path = `${projectPath(id)}/listing`;
  try {
    await requestResponse(path, { method: 'DELETE', signal });
  } catch (error) {
    throw asApiRequestError(error, path);
  }
}

export function createProjectFolder(body: StudioProjectNew, signal?: AbortSignal) {
  return readFolder('StudioProjectDocument', undefined, projectsPath, {
    method: 'POST', body: sentBody('StudioProjectNew', body, projectsPath), signal,
  });
}

export function openProjectFolder(id: string, signal?: AbortSignal) {
  return readFolder('StudioProjectOpened', undefined, `${projectPath(id)}/open`, { signal });
}

export function readProjectFolder(id: string, signal?: AbortSignal) {
  return readFolder('StudioProjectOpened', id, `${projectPath(id)}/open`, { signal });
}

export function renameProjectFolder(id: string, body: StudioProjectRename, signal?: AbortSignal) {
  const path = `${projectPath(id)}/rename`;
  return readFolder('StudioProjectDocument', id, path, {
    method: 'POST', body: sentBody('StudioProjectRename', body, path), signal,
  });
}

export function createProjectFiles(id: string, body: StudioProjectCreateFiles, signal?: AbortSignal) {
  const path = `${projectPath(id)}/files`;
  return readFolder('StudioProjectDocument', id, path, {
    method: 'POST', body: sentBody('StudioProjectCreateFiles', body, path), signal,
  });
}

export async function commandProjectMember(id: string, body: StudioMemberCommand, signal?: AbortSignal) {
  const path = `${projectPath(id)}/members/command`;
  try {
    const response = await requestJson(path, {
      method: 'POST', body: sentBody('StudioMemberCommand', body, path), signal, cache: 'no-store',
    });
    const result = parseContract('StudioMemberCommandResult', response);
    if (result.snapshot.project_id !== id) throw new Error('Response project ID does not match the folder');
    // Keep authored JSON as received, as readFolder does.
    return response as typeof result;
  } catch (error) {
    throw asApiRequestError(error, path);
  }
}

/** The key and label the Service gives a member Studio is about to create, unique in the project at `body.revision`. */
export async function nameProjectMember(id: string, body: StudioMemberNameRequest, signal?: AbortSignal) {
  const path = `${projectPath(id)}/members/name`;
  try {
    return parseContract('StudioMemberName', await requestJson(path, {
      method: 'POST', body: sentBody('StudioMemberNameRequest', body, path), signal, cache: 'no-store',
    }));
  } catch (error) {
    throw asApiRequestError(error, path);
  }
}

export async function patchProjectFolder(id: string, body: StudioProjectPatch | StudioProjectPatchBatch, signal?: AbortSignal) {
  const path = projectPath(id);
  const payload = 'files' in body ? sentBody('StudioProjectPatchBatch', body, path, 'PATCH') : sentBody('StudioProjectPatch', body, path, 'PATCH');
  return readFolder('StudioProjectMembers', id, path, { method: 'PATCH', body: payload, signal });
}

/** The members of `body.files` at `body.revision`, to merge into the snapshot of the revision before it. */
export function readProjectMembers(id: string, body: StudioProjectMembersRead, signal?: AbortSignal) {
  const path = `${projectPath(id)}/members`;
  return readFolder('StudioProjectMembers', id, path, {
    method: 'POST', body: sentBody('StudioProjectMembersRead', body, path), signal,
  });
}

/**
 * The exact bytes of each requested file revision, in request order, or the addresses whose revisions the Service no
 * longer holds. Either every file is read or none is.
 */
export async function readProjectFiles(
  id: string, body: StudioAuthoredFilesRead, signal?: AbortSignal,
): Promise<StudioAuthoredFiles | FileRevisionUnavailable> {
  const path = `${projectPath(id)}/files/read`;
  try {
    return parseContract('StudioAuthoredFiles', await requestJson(path, {
      method: 'POST', body: sentBody('StudioAuthoredFilesRead', body, path), signal, cache: 'no-store',
    }));
  } catch (error) {
    const unavailable = error instanceof ApiRequestError
      ? error.refusals.find((refusal): refusal is FileRevisionUnavailable => refusal.code === 'file_revision_unavailable') : undefined;
    if (unavailable) return unavailable;
    throw asApiRequestError(error, path);
  }
}

export function replayProjectHistory(id: string, body: StudioProjectReplay, signal?: AbortSignal) {
  const path = `${projectPath(id)}/history/replay`;
  return readFolder('StudioProjectSnapshot', id, path, {
    method: 'POST', body: sentBody('StudioProjectReplay', body, path), signal,
  });
}

export async function writeProjectPresentation(id: string, body: StudioPresentationWrite, signal?: AbortSignal) {
  const path = `${projectPath(id)}/presentation`;
  return readFolder('StudioProjectSnapshot', id, path, { method: 'PUT', body: sentBody('StudioPresentationWrite', body, path, 'PUT'), signal });
}

type ModelRequest = 'ModelEditRequest' | 'ModelUndoRequest' | 'ModelConnectionReviewRequest' | 'ModelProjectionRequest' | 'ModelFieldRequest' | 'EvaluateModelRequest'
  | 'ModelAttachmentDefaultsRequest';
type ModelResponse = 'ModelEditResponse' | 'ModelConnectionReview' | 'ModelProjection' | 'ModelFieldResponse' | 'EvaluateModelState'
  | 'ModelAttachmentDefaults';

async function modelRequest<K extends ModelRequest, R extends ModelResponse>(
  id: string, action: string, request: K, response: R, body: ContractTypeMap[K], signal?: AbortSignal,
): Promise<ContractTypeMap[R]> {
  const path = `${projectPath(id)}/model/${action}`;
  try {
    const raw = await requestJson(path, {
      method: 'POST', body: sentBody(request, body, path), signal, cache: 'no-store',
    });
    parseContract(response, raw);
    return raw as ContractTypeMap[R];
  } catch (error) {
    throw asApiRequestError(error, path);
  }
}

/** Why the service refused a Model edit, on the Model element in its place, when `error` is that refusal. */
export function modelEditRefusal(error: unknown): ModelEditRefusal | undefined {
  return error instanceof ApiRequestError
    ? error.refusals.find((refusal): refusal is ModelEditRefusal => refusal.code === 'model_edit_refused') : undefined;
}

export function editModel(id: string, body: ModelEditRequest, signal?: AbortSignal) {
  return modelRequest(id, 'edit', 'ModelEditRequest', 'ModelEditResponse', body, signal);
}

export function undoModel(id: string, body: ModelUndoRequest, signal?: AbortSignal) {
  return modelRequest(id, 'undo', 'ModelUndoRequest', 'ModelEditResponse', body, signal);
}

export function reviewModelConnections(id: string, body: ModelConnectionReviewRequest, signal?: AbortSignal) {
  return modelRequest(id, 'connections', 'ModelConnectionReviewRequest', 'ModelConnectionReview', body, signal);
}

export function readModelProjection(id: string, body: ModelProjectionRequest, signal?: AbortSignal) {
  return modelRequest(id, 'projection', 'ModelProjectionRequest', 'ModelProjection', body, signal);
}

export function projectModelFields(id: string, body: ModelFieldRequest, signal?: AbortSignal) {
  return modelRequest(id, 'fields', 'ModelFieldRequest', 'ModelFieldResponse', body, signal);
}

export function readEvaluateModel(id: string, body: EvaluateModelRequest, signal?: AbortSignal) {
  return modelRequest(id, 'evaluate-model', 'EvaluateModelRequest', 'EvaluateModelState', body, signal);
}

/** The operands the Service gives a new `operation` intervention on `owner`. */
export function readAttachmentDefaults(id: string, body: ModelAttachmentDefaultsRequest, signal?: AbortSignal) {
  return modelRequest(id, 'attachment-defaults', 'ModelAttachmentDefaultsRequest', 'ModelAttachmentDefaults', body, signal);
}


/**
 * Imports a model archive as a Loaded Model document named `query.name`, fitted to the Model `query.model`. A refusal
 * the route reports in its result (the weights do not fit, the archive is unreadable) is an outcome, not an error.
 */
export async function importLoadedModel(id: string, query: StudioLoadedModelImportQuery, archive: Blob, signal?: AbortSignal) {
  const fields = Object.entries(parseContract('StudioLoadedModelImportQuery', query)).flatMap(([field, value]) => value == null ? [] : [[field, value]]);
  const path = `${projectPath(id)}/loaded-models/import?${new URLSearchParams(fields)}`;
  try {
    const response = await requestResponse(path, {
      method: 'POST', body: archive, signal, cache: 'no-store', headers: { 'Content-Type': 'application/octet-stream' },
    });
    return parseContract('StudioLoadedModelImportResult', await response.json());
  } catch (error) {
    throw asApiRequestError(error, path);
  }
}

/** The model a Train run's checkpoint holds, as an archive file and the name the service gives it. */
export async function exportLoadedModel(id: string, body: StudioLoadedModelExportRequest, signal?: AbortSignal) {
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
