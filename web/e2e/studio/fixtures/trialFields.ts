import { expect, type APIRequestContext } from '@playwright/test';
import type {
  StudioProjectSnapshot, StudioSavedTrainKey, StudioTrialAuthoring, StudioTrialField,
} from '../../../src/generated/studioContracts';

const defaultRun: StudioSavedTrainKey = { variant: 'default', step: 'train', row: 'default' };

/**
 * The Service's Trial view of a run at the project's current revision: the read Studio's Task and Objective views use.
 * An edit that lands between reading the revision and the view makes the Service refuse the stale revision; the view is
 * then read at the revision it names.
 */
export async function trialView(request: APIRequestContext, projectId: string, run = defaultRun): Promise<StudioTrialAuthoring> {
  const path = `/api/projects/${encodeURIComponent(projectId)}`;
  let { revision } = await (await request.post(path + '/op/readProject', { data: {} })).json() as StudioProjectSnapshot;
  for (;;) {
    const response = await request.post(`${path}/op/readTrialAuthoring`, { data: { revision, run } });
    if (response.status() === 409) {
      const { refusals } = await response.json() as { refusals: { current?: string }[] };
      const current = refusals.find((refusal) => refusal.current !== undefined)?.current;
      if (current && current !== revision) {
        revision = current;
        continue;
      }
    }
    expect(response.ok(), await response.text()).toBe(true);
    return await response.json() as StudioTrialAuthoring;
  }
}

/** The field the Service shows at `path` of the view (`['task', 'variables', key, 'value']`), as Studio shows it. */
export async function trialField(request: APIRequestContext, projectId: string, path: readonly string[], run = defaultRun):
  Promise<StudioTrialField | undefined> {
  const pointer = '/' + path.map((part) => part.replace(/~/g, '~0').replace(/\//g, '~1')).join('/');
  return (await trialView(request, projectId, run)).fields.find((field) => field.path === pointer);
}

/**
 * The Service's key, in a stored Task's links, for the state `state` of the top-level component `component`, from the
 * Model values the view offers to initialize.
 */
export async function stateLinkKey(request: APIRequestContext, projectId: string, component: string, state: string, run = defaultRun) {
  const reset = (await trialView(request, projectId, run)).resets.find(({ address: { composites, element } }) =>
    !composites.length && element.kind === 'field' && element.parent.kind === 'component' && element.parent.id === component &&
    element.path.length === 2 && element.path[0] === 'state' && element.path[1] === state);
  if (!reset) throw new Error(`The Trial view offers no state ${state} of ${component} to initialize`);
  return reset.address_text;
}
