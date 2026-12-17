import { expect, type APIRequestContext, type APIResponse } from '@playwright/test';
import type {
  AnalysisDocument, Document, DocumentDifference, Project, ReportDocument, SetDocument, Step, StoredFigureDocument,
  StoredModelDocument, StoredObjectiveDocument, StoredTaskDocument, StudioProjectMembers, StudioProjectSnapshot, StudioProjectWindowMap,
  StudioRunDetails, StudioJobSubmission, StudioProjectWindowMapStep, StudioSavedTrainRuns, StudioTrainAuthoring,
} from '../../../src/generated/studioContracts';
import { withRunDetails, type EvaluationRow } from '../../../src/features/projectFolder/shownPlan';
import { checkedTrainRuns, TrainRunsRefused } from './checkedRuns';
import {
  analysisDocumentSchemaId, figureDocumentSchemaId, modelDocumentSchemaId, objectiveDocumentSchemaId, setDocumentSchemaId,
  taskDocumentSchemaId,
} from '../../../src/generated/studioContracts';

// The one module of the browser specs that reads a project's stored members (`check-e2e-stored.ts` refuses the read
// anywhere else). A spec asks what the Service makes of a project (the plan's window map, the authoring views in
// `serviceViews.ts` and `trialFields.ts`); it reads a stored member here only when its claim is a stored fact, such as
// which documents and steps exist, a member's label, or that a based document holds no differences. What a document
// looks like on disk (omitted defaults, key forms, text forms) is the Python document harness's to check, not a spec's.

/** A whole project, or the members a write changed (a reply names only the documents and steps its write changed). */
type Snapshot = Pick<StudioProjectSnapshot, 'project'> | Pick<StudioProjectMembers, 'documents' | 'steps' | 'sweep'>;
type Stored = { documents?: Record<string, Document | null>; steps?: Record<string, Step | null>; sweep?: Project['sweep'] };
const stored = (snapshot: Snapshot): Stored => 'project' in snapshot ? snapshot.project : snapshot;
type Payloads = {
  [modelDocumentSchemaId]: StoredModelDocument;
  [taskDocumentSchemaId]: StoredTaskDocument;
  [objectiveDocumentSchemaId]: StoredObjectiveDocument;
  [setDocumentSchemaId]: SetDocument;
  [analysisDocumentSchemaId]: AnalysisDocument;
  [figureDocumentSchemaId]: StoredFigureDocument;
  'feedbax.report_document.v1': ReportDocument;
};

/** The keys of the project's documents, in stored order. */
export const documentKeys = (snapshot: Snapshot) => Object.keys(stored(snapshot).documents ?? {});

/** The keys of the project's steps, in stored order. */
export const stepKeys = (snapshot: Snapshot) => Object.keys(stored(snapshot).steps ?? {});

/** Document `key`, or undefined when the project has none. */
export const storedDocument = (snapshot: Snapshot, key: string): Document | undefined => stored(snapshot).documents?.[key] ?? undefined;

/** Step `key`, or undefined when the project has none. */
export const storedStep = (snapshot: Snapshot, key: string): Step | undefined => stored(snapshot).steps?.[key] ?? undefined;

/** The project's documents and steps as stored, for a claim that an edit left them as they were. */
export const storedMembers = (snapshot: Snapshot) => ({ documents: present(stored(snapshot).documents), steps: present(stored(snapshot).steps) });

/** The members of `group` that exist (a write's reply names a deleted member as null). */
function present<T>(group: Record<string, T | null> | undefined) {
  return Object.fromEntries(Object.entries(group ?? {}).filter((entry): entry is [string, T] => entry[1] !== null));
}

/**
 * The label of each `members` member of the project's Task documents, by key, from the payload a root document stores
 * or a based one composes; the labels a spec finds a trial record's epochs and Mean's By and Align choices by.
 */
export function taskMemberLabels(snapshot: Pick<StudioProjectSnapshot, 'project' | 'composed'>, members: 'epochs' | 'variables') {
  const labels = new Map<string, string>();
  for (const [key, document] of Object.entries(snapshot.project.documents ?? {})) {
    if (document.schema !== taskDocumentSchemaId) continue;
    const task = ('payload' in document ? document.payload : snapshot.composed?.[key]) as StoredTaskDocument | undefined;
    for (const [member, { label }] of Object.entries(task?.[members] ?? {})) labels.set(member, label);
  }
  return labels;
}

/** The Scene marker each Task variable stores, by the variable's label; a variable that stores none is absent. */
export function taskVariableMarkers(snapshot: Pick<StudioProjectSnapshot, 'project' | 'composed'>) {
  const markers = new Map<string, NonNullable<StoredTaskDocument['variables'][string]['marker']>>();
  for (const [key, document] of Object.entries(snapshot.project.documents ?? {})) {
    if (document.schema !== taskDocumentSchemaId) continue;
    const task = ('payload' in document ? document.payload : snapshot.composed?.[key]) as StoredTaskDocument | undefined;
    for (const { label, marker } of Object.values(task?.variables ?? {})) if (marker) markers.set(label, marker);
  }
  return markers;
}

/** The key of the document labelled `label`. */
export function documentLabelled(snapshot: Snapshot, label: string) {
  const found = Object.entries(stored(snapshot).documents ?? {}).find(([, document]) => document?.label === label);
  if (!found) throw new Error(`The project has no document labelled ${label}`);
  return found[0];
}

/** The payload of root document `key`, typed by its schema; fails when the document is based or of another schema. */
export function payloadOf<S extends keyof Payloads>(snapshot: Snapshot, key: string, schema: S): Payloads[S] {
  const document = storedDocument(snapshot, key);
  if (!document || !('payload' in document) || document.schema !== schema) {
    throw new Error(`The project has no root ${schema} document ${key}`);
  }
  return document.payload as Payloads[S];
}

/** The base a based document `key` names, or undefined for a root document. */
export function baseOf(snapshot: Snapshot, key: string) {
  const document = storedDocument(snapshot, key);
  if (!document) throw new Error(`The project has no document ${key}`);
  return 'base' in document ? document.base.document : undefined;
}

/** The differences based document `key` stores from its base; none is `[]`. */
export function differencesOf(snapshot: Snapshot, key: string): readonly DocumentDifference[] {
  const document = storedDocument(snapshot, key);
  if (!document || !('base' in document)) throw new Error(`The project has no based document ${key}`);
  return Object.values(document.differences ?? {});
}

/** The stored project with step `key` replaced by `step`, to compare what an edit of one step leaves of the rest. */
export const replacingStep = (snapshot: Snapshot, key: string, step: Step | undefined) =>
  ({ ...stored(snapshot), steps: { ...stored(snapshot).steps, ...(step && { [key]: step }) } });

/**
 * The response of `read` at `revision`. The Service answers only the current revision, so an edit that lands between
 * reading a revision and the read makes it refuse the read; the read is then made at the revision the refusal names.
 */
async function atCurrentRevision(revision: string, read: (revision: string) => Promise<APIResponse>) {
  for (;;) {
    const response = await read(revision);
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

/** The revision the project is saved at. */
async function savedRevision(request: APIRequestContext, projectPath: string) {
  const saved = await request.post(projectPath + '/op/readProject', { data: {} });
  expect(saved.ok(), await saved.text()).toBe(true);
  return (await saved.json() as StudioProjectSnapshot).revision;
}

/** A revision's checked runs, with the detail of every Evaluate run's results, as a window that shows them all reads it. */
export type DetailedTrainRuns = Omit<StudioSavedTrainRuns, 'window_map'> & {
  window_map?: Omit<StudioProjectWindowMap, 'evaluations'> & { evaluations?: EvaluationRow[] } | null;
};

async function withDetails(request: APIRequestContext, projectPath: string, runs: StudioSavedTrainRuns): Promise<DetailedTrainRuns> {
  const keys = runs.window_map?.evaluations?.map(({ key }) => key) ?? [];
  if (!keys.length) return runs as DetailedTrainRuns;
  const reply = await request.post(`${projectPath}/run-details`, { data: { revision: runs.revision, keys } });
  // A save between the two reads refuses the details as it would the runs; `trainPlan` reads both again.
  if (reply.status() === 409) throw new TrainRunsRefused(409, await reply.text());
  expect(reply.ok(), await reply.text()).toBe(true);
  const { runs: details, notices = [] } = await reply.json() as StudioRunDetails;
  const byRun = new Map(details.map((run) => [JSON.stringify([run.key.variant, run.key.step, run.key.row]), { run, notices }]));
  return withRunDetails(runs, byRun) as DetailedTrainRuns;
}

/**
 * The project's plan with every step checked, at `revision` or, when none is given, at the revision it is saved at; a
 * refusal that names a later revision is read again at that revision, as `atCurrentRevision` does.
 */
export async function trainPlan(request: APIRequestContext, projectPath: string, revision?: string): Promise<DetailedTrainRuns> {
  const saved = await request.post(projectPath + '/op/readProject', { data: {} });
  expect(saved.ok(), await saved.text()).toBe(true);
  const origin = new URL(saved.url()).origin;
  let at = revision ?? (await saved.json() as StudioProjectSnapshot).revision;
  for (;;) {
    try {
      return await withDetails(request, projectPath, await checkedTrainRuns(origin, projectPath, at));
    } catch (error) {
      const current = error instanceof TrainRunsRefused && error.status === 409
        ? (JSON.parse(error.body) as { refusals: { current?: string }[] }).refusals.find((refusal) => refusal.current !== undefined)?.current
        : undefined;
      if (!current || current === at) throw error;
      at = current;
    }
  }
}

/** The project's window map: what the Service makes of each step, as the map draws it. */
export async function windowMap(request: APIRequestContext, projectPath: string, revision?: string): Promise<StudioProjectWindowMap> {
  const { window_map: map } = await trainPlan(request, projectPath, revision);
  if (!map) throw new Error('The plan has no window map');
  return map;
}

/** Step `step` of the default variant as the window map gives it: its inputs, documents and axes. */
export async function mappedStep(
  request: APIRequestContext, projectPath: string, revision: string, step: string, variant = 'default',
): Promise<StudioProjectWindowMapStep> {
  const found = (await windowMap(request, projectPath, revision)).steps.find((item) => item.step_id === step && item.variant === variant);
  if (!found) throw new Error(`The window map has no step ${step} in ${variant}`);
  return found;
}

/** Collections whose members carry no label of their own, so that a walk for labelled members does not find them. */
const unlabelledCollections = new Set(['wires']);

/**
 * The member keys of a project: the key of every keyed member of its documents and steps (components, ports, wires,
 * Task variables, signals, epochs, Set entries, trials, Objective terms, Analysis operations, views and figure data
 * roles, named index values), found as the keys of a collection whose members have a label, and the keys of its documents and steps. A
 * named index value with no label is shown by its key, the one key Studio shows, so it is not among them.
 */
export function memberNames(snapshot: Pick<StudioProjectSnapshot, 'project' | 'composed' | 'variant_names'>) {
  const keys = new Set<string>();
  const labels = new Set<string>();
  const layerNames = new Set<string>();
  function walk(value: unknown, collection?: string) {
    if (Array.isArray(value)) {
      for (const item of value) walk(item);
      return;
    }
    if (!value || typeof value !== 'object') return;
    for (const [key, member] of Object.entries(value)) {
      if (member && typeof member === 'object' && !Array.isArray(member)) {
        const { label } = member as { label?: unknown };
        if (typeof label === 'string') {
          keys.add(key);
          labels.add(label);
        } else if (collection !== undefined && unlabelledCollections.has(collection)) {
          keys.add(key);
        }
      }
      walk(member, key);
    }
  }
  function analysisLayers(payload: unknown) {
    const { views } = payload as AnalysisDocument;
    for (const view of Object.values(views ?? {})) {
      if (!('figure' in view)) {
        for (const role of Object.keys(view.inputs)) keys.add(role);
        continue;
      }
      if ('layers' in view.figure) for (const key of Object.keys(view.figure.layers)) layerNames.add(key);
      if ('data' in view.figure) for (const role of view.figure.data) keys.add(role);
    }
  }

  walk(snapshot.project.documents);
  walk(snapshot.project.steps);
  walk(snapshot.composed);
  for (const [key, document] of Object.entries(snapshot.project.documents ?? {})) {
    if (document.schema !== analysisDocumentSchemaId) continue;
    analysisLayers('payload' in document ? document.payload : snapshot.composed?.[key]);
  }
  for (const step of Object.values(snapshot.project.steps ?? {})) {
    if (step.kind === 'analyze' && 'inline' in step.base) analysisLayers(step.base.inline);
  }
  // A variant can introduce members of its own and label existing ones differently.
  for (const variant of Object.values(snapshot.variant_names)) {
    for (const group of [variant.documents, variant.steps]) {
      for (const [key, label] of Object.entries(group)) {
        keys.add(key);
        labels.add(label);
      }
    }
  }
  return { keys: [...keys].filter((key) => !labels.has(key)), labels, layerNames: [...layerNames] };
}

/**
 * The value at JSON pointer `pointer` of the step or document `address` names, as an edit addresses it; undefined
 * when nothing is stored there.
 */
export function storedValue(snapshot: Snapshot, address: { readonly kind: 'step' | 'document'; readonly id: string }, pointer: string): unknown {
  const { steps, documents } = stored(snapshot);
  const member: unknown = address.kind === 'step' ? steps?.[address.id] : documents?.[address.id];
  return pointer.split('/').slice(1).map((part) => part.replace(/~1/g, '/').replace(/~0/g, '~'))
    .reduce<unknown>((value, part) => value !== null && typeof value === 'object' ? (value as Record<string, unknown>)[part] : undefined, member);
}

/** The project's own sweep (its variant rows) as stored, for a claim that an edit left it as it was. */
export const storedSweep = (snapshot: Snapshot) => stored(snapshot).sweep;

/** The payload of root `document`, typed by its schema; fails for a based document or another schema. */
export function documentPayload<S extends keyof Payloads>(document: Document | undefined, schema: S): Payloads[S] {
  if (!document || !('payload' in document) || document.schema !== schema) throw new Error(`Not a root ${schema} document`);
  return document.payload as Payloads[S];
}

/**
 * The value the field labelled `label` of Train step `step` shows, as the Runs view reads it at the project's current
 * revision; an edit that lands between reading the revision and the read is read again at the revision it names.
 */
export async function trainField(request: APIRequestContext, projectPath: string, step: string, label: string) {
  const response = await atCurrentRevision(await savedRevision(request, projectPath),
    (revision) => request.post(`${projectPath}/op/readTrainAuthoring`, { data: { step, revision } }));
  const field = (await response.json() as StudioTrainAuthoring).fields.find((item) => item.label === label);
  if (!field) throw new Error(`Train step ${step} shows no field ${label}`);
  return field.value;
}

/**
 * The documents step `step` reads at `revision`, by the part each fills (`model`, `task`, `objective`, `training`), as
 * the plan resolves them; a reference the plan cannot resolve is absent.
 */
export async function stepDocuments(
  request: APIRequestContext, projectPath: string, revision: string, step: string, variant = 'default',
): Promise<Readonly<Record<string, string>>> {
  const { document_ids: documents } = await mappedStep(request, projectPath, revision, step, variant);
  return Object.fromEntries(Object.entries(documents).map(([path, document]) => [path.split('.').at(-1)!, document]));
}

/** The items of a Run submission for `step`'s runs (an Analyze answers per element); Run also answers for the upstream it reuses. */
export function submittedFor(items: StudioJobSubmission['items'], step: string): StudioJobSubmission['items'] {
  return items.filter(({ run_key }) => (JSON.parse(run_key.split('/elements/')[0]) as string[])[1] === step);
}
