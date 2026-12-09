import { setDocumentSchemaId, type Project, type SetTrialSampling, type TrialSetField } from '@/generated/studioContracts';
import type { PlanStepView } from '@/features/pipeline/planView';
import { selectedRuns, type PipelineSelection } from '@/features/pipeline/selection';
import { unvalued } from '../projectWindowPlan';

/** How a step uses a Set: across runs, as the axis `axis` of its runs, or in trials, as the placement `axis`. */
export type SetUse =
  | { readonly set: string; readonly axis: string; readonly use: 'across_runs' }
  | { readonly set: string; readonly axis: string; readonly use: 'in_trials'; readonly sampling: SetTrialSampling['kind'] };

/** The Sets `step` uses, those across runs first, each in its authored order. */
export function stepSetUses(project: Project, step: string): SetUse[] {
  const authored = project.steps?.[step];
  if (!authored) return [];
  const across = Object.entries(authored.sweep?.axes ?? {}).flatMap(([axis, read]): SetUse[] =>
    read && 'set' in read ? [{ set: read.set, axis, use: 'across_runs' }] : []);
  const trials = Object.entries(stepSetFields(project, step)).map(([axis, field]): SetUse =>
    ({ set: field.axis.set, axis, use: 'in_trials', sampling: field.sampling.kind }));
  return [...across, ...trials];
}

/** The Sets `step` uses in trials: its base step's, with its own replacing or removing them by name. */
function stepSetFields(project: Project, step: string, seen: ReadonlySet<string> = new Set()): Record<string, TrialSetField> {
  const authored = project.steps?.[step];
  if (!authored || seen.has(step)) return {};
  const base = 'step' in authored.base && !authored.base.unresolved
    ? stepSetFields(project, authored.base.step, new Set([...seen, step])) : {};
  const fields = { ...base };
  for (const [axis, field] of Object.entries(authored.set_fields ?? {})) {
    if (field) fields[axis] = field;
    else delete fields[axis];
  }
  return fields;
}

/** The steps that use `set`, in either way. */
export function setSteps(project: Project, set: string): string[] {
  return Object.keys(project.steps ?? {}).filter((step) => stepSetUses(project, step).some((use) => use.set === set));
}

/** The project's Sets: the ones `step` uses, in the order it uses them, then the others by name. */
export function projectSets(project: Project, step: string | undefined) {
  const documents = project.documents ?? {};
  const used = [...new Set((step ? stepSetUses(project, step) : []).map(({ set }) => set))].filter((set) => set in documents);
  const others = Object.keys(documents).filter((id) => documents[id].schema === setDocumentSchemaId && !used.includes(id))
    .sort((left, right) => documents[left].label.localeCompare(documents[right].label, undefined, { numeric: true }));
  return { used, others };
}

/** A Set's entry, or one member of a family entry. */
export interface EntryPlace {
  readonly entry: string;
  readonly member?: string;
}

/**
 * The entry a value of an axis that reads a Set names: the entry itself, or a member of a family entry, whose key is
 * the entry's followed by its index values' keys (`pulse-x-minus`). A key that could be either family's prefix is the
 * longer family's.
 */
export function entryOfValue(entries: Readonly<Record<string, { readonly over?: unknown }>>, value: string): EntryPlace | undefined {
  if (value in entries) return { entry: value };
  const family = Object.keys(entries).filter((key) => entries[key].over && value.startsWith(`${key}-`))
    .sort((left, right) => right.length - left.length)[0];
  return family === undefined ? undefined : { entry: family, member: value };
}

/** The rows a run selection marks in the table of a Set the step uses across runs on `axis`, and the one in scope. */
export interface RunRows {
  /** Every entry a selected run reads. */
  readonly entries: ReadonlySet<string>;
  /** The entry every selected run reads, with the member they read where that is one too. */
  readonly scope?: EntryPlace;
}

/**
 * The rows `selection` marks: a step selected whole marks none, and runs mark the entries they read; when they all
 * read one entry, that entry is in scope.
 */
export function runRows(step: PlanStepView, selection: PipelineSelection | null, axis: string,
  entries: Readonly<Record<string, { readonly over?: unknown }>>): RunRows {
  if (!selection || selection.kind === 'steps') return { entries: new Set() };
  const places = selectedRuns(step, selection).flatMap((run) => {
    const value = run.values[axis];
    const place = value === undefined || value === unvalued ? undefined : entryOfValue(entries, value);
    return place ? [place] : [];
  });
  const chosen = new Set(places.map(({ entry }) => entry));
  if (chosen.size !== 1) return { entries: chosen };
  const members = new Set(places.map(({ member }) => member));
  const [entry] = chosen;
  const [member] = members;
  return { entries: chosen, scope: members.size === 1 && member !== undefined ? { entry, member } : { entry } };
}

/** The values of the step's axis `axis` that `entry` stands for: its own, or its members'. */
export function entryValues(step: PlanStepView, axis: string, entries: Readonly<Record<string, { readonly over?: unknown }>>, entry: string) {
  return (step.sweeps.find(({ id }) => id === axis)?.values ?? [])
    .flatMap(({ id }) => entryOfValue(entries, id)?.entry === entry ? [id] : []);
}
