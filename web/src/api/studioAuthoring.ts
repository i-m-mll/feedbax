import { useQuery } from '@tanstack/react-query';
import { Answered, ApiRequestError, asApiRequestError, call, failedResponse, operationPath, requestJson, sentBody } from '@/api/request';
import { composedDrawn, type Composed } from '@/api/jobs';
import type { CatalogEntry } from '@/components/ui/CatalogPicker';
import {
  parseContract,
  type ContractName,
  type ContractTypeMap,
  type StudioAuthoringCatalog,
  type StudioCheckpointRuleRequest,
  type StudioInputBindingRequest,
  type StudioRemovedRunsRequest,
  type StudioSetEditRequest,
  type StudioSubsetToRowsRequest,
  type StudioTrialAuthoringRequest,
  type StudioTrialExpressionMenuRequest,
  type StudioTrialStructureDraw,
  type StudioTrialStructureRequest,
  type StudioValidationMembers,
  type StudioValidationMembersRequest,
  type StudioTrainAuthoringRequest,
  type StudioTrainStartRequest,
  type StudioRunTaskTrialSampleRequest,
  type TaskTrialSampleResponse,
} from '@/generated/studioContracts';

export async function prepareCheckpointRuleEdit(project: string, body: StudioCheckpointRuleRequest, signal: AbortSignal) {
  const edit = await call('prepareCheckpointRuleEdit', body, { project, signal });
  if (edit.revision !== body.revision) {
    throw new ApiRequestError('response', operationPath('prepareCheckpointRuleEdit', project), 'The checkpoint edit revision changed');
  }
  return edit;
}

export async function prepareTrainStart(project: string, body: StudioTrainStartRequest, signal: AbortSignal) {
  const edit = await call('prepareTrainStart', body, { project, signal });
  if (edit.revision !== body.revision) {
    throw new ApiRequestError('response', operationPath('prepareTrainStart', project), 'The start edit revision changed');
  }
  return edit;
}

/** The step file that binds an input for the selected runs: on their sweep value, or the sweep's exception for them. */
export async function prepareInputBinding(project: string, body: StudioInputBindingRequest, signal: AbortSignal) {
  const edit = await call('prepareInputBinding', body, { project, signal });
  if (edit.revision !== body.revision) {
    throw new ApiRequestError('response', operationPath('prepareInputBinding', project), 'The input edit revision changed');
  }
  return edit;
}

export async function prepareSubsetToRows(project: string, body: StudioSubsetToRowsRequest, signal: AbortSignal) {
  const edit = await call('prepareSubsetToRows', body, { project, signal });
  if (edit.revision !== body.revision) {
    throw new ApiRequestError('response', operationPath('prepareSubsetToRows', project), 'The subset edit revision changed');
  }
  return edit;
}

/** The files that store a Set edit, at the revision it was asked at. */
export async function prepareSetEdit(project: string, body: StudioSetEditRequest, signal: AbortSignal) {
  const edit = await call('prepareSetEdit', body, { project, signal });
  if (edit.revision !== body.revision) {
    throw new ApiRequestError('response', operationPath('prepareSetEdit', project), 'The set edit revision changed');
  }
  return edit;
}

/** The planned runs the files would remove or replace, keyed as the window map keys its rows. */
export async function reviewRemovedRuns(project: string, body: StudioRemovedRunsRequest, signal: AbortSignal) {
  const removed = await call('reviewRemovedRuns', body, { project, signal });
  if (removed.revision !== body.revision) {
    throw new ApiRequestError('response', operationPath('reviewRemovedRuns', project), 'The removal review revision changed');
  }
  return removed.runs;
}

export async function readStudioTrainAuthoring(project: string, body: StudioTrainAuthoringRequest, signal: AbortSignal) {
  const projection = await call('readTrainAuthoring', body, { project, signal });
  if (projection.project_id !== project || projection.step_id !== body.step || projection.revision !== body.revision) {
    throw new ApiRequestError('response', operationPath('readTrainAuthoring', project),
      'Authoring response does not match the requested step revision');
  }
  return projection;
}

export async function readStudioTrialAuthoring(project: string, body: StudioTrialAuthoringRequest, signal: AbortSignal) {
  const projection = await call('readTrialAuthoring', body, { project, signal });
  if (projection.revision !== body.revision || projection.run.step !== body.run.step ||
      projection.run.row !== body.run.row || projection.run.variant !== body.run.variant) {
    throw new ApiRequestError('response', operationPath('readTrialAuthoring', project),
      'Trial authoring response does not match the selected revision and row');
  }
  return projection;
}

/** The functions and names that fit at one part of an expression of a trial authoring view, or the answer that the view
 * is no longer held by the service. */
export async function readTrialExpressionMenu(project: string, body: StudioTrialExpressionMenuRequest, signal: AbortSignal) {
  const site = await call('readTrialExpressionMenu', body, { project, signal });
  if (site instanceof Answered) return site;
  if (JSON.stringify(site.path) !== JSON.stringify(body.part)) {
    throw new ApiRequestError('response', operationPath('readTrialExpressionMenu', project), 'The expression menu is not of the requested part');
  }
  return site;
}

/** The rules process at `rules` answering `body` at `route`: a function of the request alone. */
async function askRules<Request extends ContractName, Answer extends ContractName>(
  rules: string, route: string, request: Request, answer: Answer, body: ContractTypeMap[Request], signal: AbortSignal,
): Promise<ContractTypeMap[Answer]> {
  const path = rules + route;
  const sent = sentBody(request, body, path);
  let response: Response;
  try {
    response = await fetch(path, { method: 'POST', body: sent, headers: { 'Content-Type': 'application/json' }, signal });
  } catch (error) {
    if (signal.aborted) throw error;
    throw new ApiRequestError('network', path, 'The rules process did not answer.', { cause: error, method: 'POST' });
  }
  if (!response.ok) throw await failedResponse(path, response, 'POST');
  try {
    return parseContract(answer, await response.json());
  } catch (error) {
    throw asApiRequestError(error, path);
  }
}

/** The task of a trial authoring read once structure changes are stored, as the rules process at `rules` draws it. */
export const drawTrialStructure = (rules: string, body: StudioTrialStructureRequest, signal: AbortSignal): Promise<StudioTrialStructureDraw> =>
  askRules(rules, '/structure', 'StudioTrialStructureRequest', 'StudioTrialStructureDraw', body, signal);

/** The members of a validation trial family, as the rules process at `rules` lists them. */
export const readValidationMembers = (rules: string, body: StudioValidationMembersRequest, signal: AbortSignal): Promise<StudioValidationMembers> =>
  askRules(rules, '/validation-members', 'StudioValidationMembersRequest', 'StudioValidationMembers', body, signal);

/** A registry's declarations as catalog rows: label, and the package that declares each. */
export function catalogEntries(
  catalog: StudioAuthoringCatalog | undefined, family: keyof StudioAuthoringCatalog['registries'],
): CatalogEntry[] {
  if (!catalog) return [];
  const { entries, origins } = catalog.registries[family];
  return entries.map(({ key, label }) => ({ key, label, package: origins[key]?.package }));
}

/** The registries of declarations, read once per session. */
export const authoringCatalogQuery = {
  queryKey: ['authoring-catalog'],
  queryFn: ({ signal }: { signal: AbortSignal }) => call('readAuthoringCatalog', {}, { signal }),
  staleTime: Infinity,
} as const;

export function useAuthoringCatalog() {
  return useQuery(authoringCatalogQuery);
}

/** Trials drawn from a saved run's documents, through the function that draws training trials. */
export async function sampleTaskTrials(body: StudioRunTaskTrialSampleRequest, signal: AbortSignal): Promise<TaskTrialSample> {
  const path = '/api/execution/task-trials/sample';
  try {
    const response = await requestJson(path, {
      method: 'POST', body: sentBody('StudioRunTaskTrialSampleRequest', body, path), cache: 'no-store', signal,
    });
    const sample = parseContract('TaskTrialSampleResponse', response);
    return { ...sample, drawn: composedDrawn(sample.drawn) };
  } catch (error) {
    throw asApiRequestError(error, path);
  }
}

/** A sampling reply as its readers use it, its trial records composed. */
export type TaskTrialSample = Omit<TaskTrialSampleResponse, 'drawn'> & { readonly drawn: Composed<TaskTrialSampleResponse['drawn']> };
