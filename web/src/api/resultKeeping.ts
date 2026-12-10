import { ApiRequestError, asApiRequestError, requestJson, requestResponse, sentBody } from '@/api/request';
import {
  parseContract, StudioResultKeepingRefusalSchema, type ContractName, type ContractTypeMap, type StudioResultKeepHeldRequest,
  type StudioResultKeepRequest, type StudioResultRecomputeRequest,
} from '@/generated/studioContracts';

const keepingPath = (project: string, route: string) => `/api/projects/${encodeURIComponent(project)}/result-keeping/${route}`;

/** Stop Keeping Result refused because the Train or Evaluate step `reader` reads the output. */
export class ReadByStep extends Error {
  readonly reader: string;

  constructor(reader: string, detail: string) {
    super(detail);
    this.name = 'ReadByStep';
    this.reader = reader;
  }
}

async function post<K extends ContractName, S extends ContractName>(
  path: string, answer: K, sent: { contract: S; body: ContractTypeMap[S] },
) {
  try {
    return parseContract(answer, await requestJson(path, { method: 'POST', cache: 'no-store', body: sentBody(sent.contract, sent.body, path) }));
  } catch (error) {
    const refusal = error instanceof ApiRequestError && error.status === 409
      ? StudioResultKeepingRefusalSchema.safeParse(error.detail) : undefined;
    const reader = refusal?.success && refusal.data.code === 'read_by_heavy_step' ? /^\/steps\/([^/]+)\//.exec(refusal.data.path)?.[1] : undefined;
    if (reader && refusal?.success) throw new ReadByStep(reader, refusal.data.detail);
    throw asApiRequestError(error, path);
  }
}

/** The edit that sets whether the Store keeps an Analyze node's output, or a step's nodes', to be saved as one change. */
export function resultKeepEdit(project: string, body: StudioResultKeepRequest) {
  return post(keepingPath(project, 'edit'), 'StudioResultKeepEdit', { contract: 'StudioResultKeepRequest', body });
}

/** After Keep Result is saved: the Store takes the outputs of the kept nodes that the Host still holds. */
export function keepHeldResults(project: string, body: StudioResultKeepHeldRequest) {
  return post(keepingPath(project, 'held'), 'StudioResultsKept', { contract: 'StudioResultKeepHeldRequest', body });
}

/** Recompute Result: hold the released outputs for this window and make them again. */
export function recomputeResults(project: string, body: StudioResultRecomputeRequest) {
  return post(keepingPath(project, 'recompute'), 'StudioResultRecomputed', { contract: 'StudioResultRecomputeRequest', body });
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
