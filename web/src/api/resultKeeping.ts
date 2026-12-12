import { asApiRequestError, requestJson, requestResponse, sentBody } from '@/api/request';
import {
  parseContract, type ContractName, type ContractTypeMap, type StudioResultKeepHeldRequest,
  type StudioRemoveKeptRequest, type StudioResultKeepRequest, type StudioResultRecomputeRequest, type StudioRunOutputsRequest, type StudioPlannedOutputsRequest,
} from '@/generated/studioContracts';

const keepingPath = (project: string, route: string) => `/api/projects/${encodeURIComponent(project)}/result-keeping/${route}`;

async function post<K extends ContractName, S extends ContractName>(
  path: string, answer: K, sent: { contract: S; body: ContractTypeMap[S] },
) {
  try {
    return parseContract(answer, await requestJson(path, { method: 'POST', cache: 'no-store', body: sentBody(sent.contract, sent.body, path) }));
  } catch (error) {
    throw asApiRequestError(error, path);
  }
}

/** The edit that sets whether the Store keeps an Analyze node's output, or a step's nodes', to be saved as one change. */
export function resultKeepEdit(project: string, body: StudioResultKeepRequest) {
  return post(keepingPath(project, 'edit'), 'StudioResultKeepEdit', { contract: 'StudioResultKeepRequest', body });
}

/** Remove Kept Result: release from the Store the kept outputs of the nodes the saved project marks not kept. */
export function removeKeptResults(project: string, body: StudioRemoveKeptRequest) {
  return post(keepingPath(project, 'remove-kept'), 'StudioKeptRemoved', { contract: 'StudioRemoveKeptRequest', body });
}

/** After Keep Result is saved: the Store takes the outputs of the kept nodes that the Host still holds. */
export function keepHeldResults(project: string, body: StudioResultKeepHeldRequest) {
  return post(keepingPath(project, 'held'), 'StudioResultsKept', { contract: 'StudioResultKeepHeldRequest', body });
}

/** Recompute Result: hold the released outputs for this window and make them again. */
export function recomputeResults(project: string, body: StudioResultRecomputeRequest) {
  return post(keepingPath(project, 'recompute'), 'StudioResultRecomputed', { contract: 'StudioResultRecomputeRequest', body });
}

/** The outputs an Evaluate step's runs can make, with their expected sizes and whether each is kept. */
export function plannedOutputs(project: string, body: StudioPlannedOutputsRequest) {
  return post(keepingPath(project, 'planned-outputs'), 'StudioPlannedOutputs', { contract: 'StudioPlannedOutputsRequest', body });
}

/** The outputs of a run's current result, with their recorded sizes, whether each is kept, and the steps that read it. */
export function resultOutputs(project: string, body: StudioRunOutputsRequest) {
  return post(keepingPath(project, 'outputs'), 'StudioRunOutputs', { contract: 'StudioRunOutputsRequest', body });
}

/** Renews this window's hold on the outputs of `requests`, whose values it shows. */
export async function holdResults(project: string, requests: readonly string[]) {
  const path = keepingPath(project, 'holds');
  try {
    await requestResponse(path, {
      method: 'POST', body: sentBody('StudioResultHoldRequest', { request_ids: [...requests] }, path),
    });
  } catch (error) {
    throw asApiRequestError(error, path);
  }
}
