import { asApiRequestError, requestJson, sentBody, type RequestOptions } from '@/api/request';
import { parseContract, type ContractName } from '@/generated/studioContracts';

const storePath = (project: string, route: string) => `/api/projects/${encodeURIComponent(project)}/store/${route}`;

async function ask<K extends ContractName>(path: string, answer: K, init: RequestOptions) {
  try {
    return parseContract(answer, await requestJson(path, { cache: 'no-store', ...init }));
  } catch (error) {
    throw asApiRequestError(error, path);
  }
}

/** What Remove Past Results removes: the collection plan of the project's Store. */
export function collectionPlan(project: string, signal: AbortSignal) {
  return ask(storePath(project, 'collection'), 'StudioCollectionPlan', { signal });
}

/** Remove Past Results: remove what the plan `plan` lists and is still removable. */
export function applyCollection(project: string, plan: string) {
  const path = storePath(project, 'collection');
  return ask(path, 'StudioCollectionApplied', { method: 'POST', writes: true, body: sentBody('StudioCollectionApply', { plan }, path) });
}

/** Restore: put back the newest removal the trash holds. */
export function restoreRemoval(project: string) {
  return ask(storePath(project, 'trash/restore'), 'StudioRemovalRestored', { method: 'POST', writes: true });
}

/** Empty Trash: delete everything the trash holds. */
export function emptyTrash(project: string) {
  return ask(storePath(project, 'trash/empty'), 'StudioTrashEmptied', { method: 'POST', writes: true });
}
