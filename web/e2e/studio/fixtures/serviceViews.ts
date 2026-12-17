import { expect, type APIRequestContext, type Page } from '@playwright/test';
import type {
  ModelFieldResponse, StudioAnalyzeAuthoring, StudioChoice, ModelFieldView, StudioProjectSnapshot, StudioSavedTrainKey, StudioTrainAuthoring,
} from '../../../src/generated/studioContracts';
import { seedManagedProject } from './canonicalTrain';
import type { Seed } from './seeds/registry';
import { readSaved } from './page';
import { inputNameText } from '../../../src/features/projectFolder/inputName';

// The Service's own reads of a project, for specs whose claim is a value rather than the form a document stores it in.

/**
 * A read posted at the project's current revision. An edit that lands between reading the revision and the read makes
 * the Service refuse the stale revision; the read is then posted at the revision it names.
 */
async function readAtCurrent(request: APIRequestContext, projectPath: string, path: string, body: object) {
  let { revision } = await readSaved(request, projectPath);
  for (;;) {
    const response = await request.post(projectPath + path, { data: { ...body, revision } });
    if (response.status() === 409) {
      const { refusals } = await response.json() as { refusals: { current?: string }[] };
      const current = refusals.find((refusal) => refusal.current !== undefined)?.current;
      if (current && current !== revision) {
        revision = current;
        continue;
      }
    }
    expect(response.ok(), await response.text()).toBe(true);
    return response;
  }
}

/** The settings a Train step's runs train with, the method's defaults filled in, as the Runs view draws them. */
export async function trainSettings(request: APIRequestContext, projectPath: string, step = 'train', run?: StudioSavedTrainKey) {
  const response = await readAtCurrent(request, projectPath, '/op/readTrainAuthoring', run ? { step, run } : { step });
  return (await response.json() as StudioTrainAuthoring).settings;
}

/** The fields the Inspector shows for the top-level component `component` of Model document `document`. */
export async function modelFields(
  request: APIRequestContext, projectPath: string, document: string, component: string, run?: StudioSavedTrainKey,
): Promise<ModelFieldView[]> {
  const response = await readAtCurrent(request, projectPath, '/op/readModelFields', {
    document, owner: { composites: [], element: { kind: 'component', id: component } }, ...(run && { run }),
  });
  return (await response.json() as ModelFieldResponse).fields ?? [];
}

/** The Inspector's field labelled `label`; the shared helpers above give its value, address text and sweep. */
export async function modelField(
  request: APIRequestContext, projectPath: string, document: string, component: string, label: string, run?: StudioSavedTrainKey,
) {
  const field = (await modelFields(request, projectPath, document, component, run)).find((item) => item.label === label);
  if (!field) throw new Error(`The Model ${document} shows no field ${label} on ${component}`);
  return field;
}

/** The project the Service stores for `files`, created in a project of their own: what any project holding them stores. */
export async function storedProject(request: APIRequestContext, files: readonly Seed[]): Promise<StudioProjectSnapshot['project']> {
  return (await seedManagedProject(request, files)).snapshot.project;
}

/** The names the Service gives the declared inputs of the next Analyze the page reads: what each binds, or its kind. */
export async function analyzeInputNames(page: Page): Promise<Readonly<Record<string, string>>> {
  const response = await page.waitForResponse((reply) => reply.request().method() === 'POST' &&
    new URL(reply.url()).pathname.endsWith('/op/readAnalyzeAuthoring') && reply.ok());
  const names = (await response.json() as StudioAnalyzeAuthoring).input_names ?? {};
  return Object.fromEntries(Object.entries(names).map(([input, sources]) => [input, inputNameText(sources)]));
}

/** What the Service says of the Analyze `step` as saved: its data's choices, and its figures' names and statuses. */
export async function analyzeCatalog(request: APIRequestContext, projectPath: string, step: string) {
  const response = await readAtCurrent(request, projectPath, '/op/readAnalyzeAuthoring', {
    key: { variant: 'default', step, row: 'default' },
  });
  return await response.json() as StudioAnalyzeAuthoring;
}

/** The label the Service offers the stored `value` by. */
export function choiceLabel(choices: readonly StudioChoice[], value: string) {
  const choice = choices.find((choice) => choice.value === value);
  if (!choice) throw new Error(`The Service does not offer ${value}`);
  return choice.label;
}
