import { useAuthoringCatalog } from '@/api/studioAuthoring';
import { studioAccessibleName, studioFormat, studioName, studioValueType } from '@/components/activity/studioVocabulary';
import { reasonOf, type FieldModel } from '@/components/values/fieldModel';
import { rawField } from '@/components/values/adapters/raw';
import {
  type StudioNamedValueType, type SetVariableOrigin, type StoredTaskDocument, type StoredVariable, type StudioTrialReset,
  type ValueType,
} from '@/generated/studioContracts';
import { canonicalJsonV2 } from '@/utils/canonicalJsonV2';
import { authoredPointer } from '../authoredEdits';
import { freshKey, hasMember } from '../memberKeys';
import { addressKey } from '../model/modelGraph';
import {
  changedAt, initializesAnchor, startAnchor, trialField, TrialTaskInspector, variableAnchor, type Commit, type OutlineSelection,
  type TrialRuns, type TrialView,
} from '../StudioTrialAuthoring';
import { taskVariableName } from './setEntries';
import { VariableInspector } from './TaskInspector';
import { TrialGridInspector, TrialTaskGrid } from './trialGrid';
import type { TrialShown } from './trialSample';
import { TaskVariables, type VariableEdits } from './TaskVariables';
import { TaskDocumentBody } from './TaskView';
import { TaskSetInspector, TaskSets, type TaskSetUses } from './TaskSets';
import { ValidationTrialInspector, ValidationTrials } from './ValidationTrials';
import type { StudioSetEntryParts, WeightPart } from '@/generated/studioContracts';
import type { ReactNode } from 'react';
import {
  selectionOf, type EntryTask, type ModelStart, type SetEntryWeight, type TaskSelection, type TaskSet, type TaskVariable,
  type UnstartedValue, type VariableInitializes,
} from './taskModel';
import { studioLabel } from '@/help/StudioName';

export const sameType = (a: ValueType, b: ValueType) => studioValueType(a) === studioValueType(b);

/** A type's nonzero dimension exponents: an authored type omits the dimensions it does not carry. */
const exponents = ({ dimensions = {} }: ValueType) => Object.fromEntries(Object.entries(dimensions).filter(([, exponent]) => exponent));

/** Whether a Model field of type `field` takes a variable of type `variable`, as the service checks a link. */
export const fits = (field: ValueType, variable: ValueType) => {
  const target = field.shape ?? [];
  const source = variable.shape ?? [];
  const offset = target.length - source.length;
  return offset >= 0 && source.every((size, index) => size === 1 || size === target[offset + index])
    && canonicalJsonV2(exponents(field)) === canonicalJsonV2(exponents(variable))
    && (field.space == null || variable.space == null || field.space === variable.space)
    && (field.base === variable.base || field.base === 'real' && variable.base === 'integer');
};

export const typeName = (type: ValueType, types: readonly StudioNamedValueType[]) =>
  types.find((named) => sameType(named.type, type))?.name ?? studioValueType(type);

/** The Set entry that adds a variable, with the variable's key there. */
interface Owner {
  readonly entry: EntryTask;
  readonly variable: string;
}

const variableName = (view: TrialView, key: string, variable: StoredVariable) => taskVariableName(view, key, variable).name;

/** Each variable a Set entry adds, by its id in the trials, with its entry as the read names it. */
function owners(view: TrialView, entryOf?: (origin: SetVariableOrigin) => EntryTask | undefined): ReadonlyMap<string, Owner> {
  return new Map(view.variables.flatMap(({ id, set_entry }) => {
    const entry = set_entry && entryOf?.(set_entry);
    return entry ? [[id, { entry, variable: set_entry.variable }] as const] : [];
  }));
}

/** The entry's variables with `key`'s replaced by `update`'s result, or left out where that is none. */
const updated = (entry: EntryTask, key: string, update: (variable: StoredVariable) => StoredVariable | undefined) =>
  Object.fromEntries(Object.entries(entry.variables).flatMap(([own, variable]) => {
    if (own !== key) return [[own, variable]];
    const next = update(variable);
    return next ? [[own, next]] : [];
  }));

export function startOf(reset: StudioTrialReset): ModelStart {
  const components = (reset.address.composites?.length ?? 0) + 1;
  const name = [...reset.path.slice(0, components), reset.path.slice(components).join(' ')].join(' · ');
  return { id: reset.address_text, name, path: reset.path };
}

/** A linked Model field the paired Model does not have, by the path the Service names it with. */
function missingStart(view: TrialView, id: string): ModelStart {
  const path = view.unresolved_links.find(({ key }) => key === id)?.path;
  if (!path) throw new Error(`The Task view links ${id}, which it neither resolves nor names as unresolved`);
  const [component, ...segments] = path;
  return { id, name: [component, segments.join(' ')].filter(Boolean).join(' · '), path };
}

/** The Model values the variable `key` initializes, the choice of those its type fits, and its links' problem and change. */
function initializes(view: TrialView, task: StoredTaskDocument, key: string, variable: StoredVariable,
  commit?: Commit, owner?: Owner): VariableInitializes {
  const starts = new Map(view.resets.map((reset) => [reset.address_text, reset]));
  const fields = new Set(Object.entries(task.links ?? {}).flatMap(([field, linked]) => linked === key ? [field] : []));
  const reason = view.problems.find(({ path = [] }) => path[0] === 'links' && fields.has(String(path[1])))?.reason;
  const from = view.changedFrom.task;
  const pointers = [...fields].map((field) => authoredPointer(['links', field]));
  const differs = from && view.task_changed?.some((path) => path === '/links' || pointers.includes(path));
  return {
    anchor: initializesAnchor(key),
    chosen: [...fields].map((field) => { const reset = starts.get(field); return reset ? startOf(reset) : missingStart(view, field); }),
    options: view.resets.filter((reset) => fits(reset.type, variable.type)).map(startOf),
    reason,
    changed: differs ? {
      from, reset: commit && (() => commit(studioName('reset'), { kind: 'reset', document: 'task', paths: ['/links'] })),
    } : undefined,
    toggle: owner ? owner.entry.write && ((field) => owner.entry.write!(studioAccessibleName('set', studioName('initializes')), {
      task_links: Object.fromEntries([
        ...Object.entries(owner.entry.links).filter(([linked]) => linked !== field),
        ...fields.has(field) ? [] : [[field, owner.variable]],
      ]),
    })) : commit && (async (field) => reasonOf(await commit(studioAccessibleName('set', studioName('initializes')), {
      kind: 'structure', changes: [{ op: 'link', address_text: field, variable: fields.has(field) ? null : key }],
    }))),
  };
}

/** The paired Model's values no variable of `task` initializes that the Task has a problem with. */
function unstarted(view: TrialView, task: StoredTaskDocument, types: readonly StudioNamedValueType[], commit?: Commit): UnstartedValue[] {
  const linked = new Set(Object.entries(task.links ?? {}).flatMap(([field, variable]) => hasMember(task.variables, variable) ? [field] : []));
  return view.resets.flatMap((reset) => {
    const id = reset.address_text;
    const reason = view.problems.find(({ path = [] }) => path[0] === 'links' && path[1] === id)?.reason;
    if (linked.has(id) || !reason) return [];
    return [{
      ...startOf(reset), anchor: startAnchor(addressKey(reset.address)), reason, type: typeName(reset.type, types), valueType: reset.type,
      variables: Object.entries(task.variables).flatMap(([key, variable]) =>
        fits(reset.type, variable.type) ? [{ id: key, name: variableName(view, key, variable) }] : []),
      initialize: commit && (async (variable: string) => reasonOf(await commit(studioAccessibleName('set', studioName('initializes')), {
        kind: 'structure', changes: [{ op: 'link', address_text: id, variable }],
      }))),
    }];
  });
}

/** The variables of the task document the step reads, each with its Type and Value fields. */
function variables(view: TrialView, task: StoredTaskDocument, types: readonly StudioNamedValueType[], commit?: Commit,
  runs?: TrialRuns, owned: ReadonlyMap<string, Owner> = new Map()): TaskVariable[] {
  const levels = new Map(view.variables.map(({ id, level }) => [id, level]));
  return Object.entries(task.variables).map(([key, variable]): TaskVariable => {
    const owner = owned.get(key);
    const stored = (field: string) => authoredPointer(['variables', key, field]);
    const named = types.find(({ type }) => sameType(type, variable.type));
    const name = typeName(variable.type, types);
    const options = [...named ? [] : [{ value: name, label: name }], ...types.map(({ name }) => ({ value: name, label: name }))];
    const typeChoice = rawField({
      id: `type:${key}`, ...studioLabel('type'), value: name, type: { kind: 'choice', options },
      changed: changedAt(view, 'task', stored('type'), commit),
      change: (owner ? owner.entry.write : commit) && (async (chosen) => {
        const type = types.find((item) => item.name === chosen)?.type;
        if (!type) return undefined;
        if (owner) return owner.entry.write!(studioAccessibleName('set', studioName('type')),
          { task_variables: updated(owner.entry, owner.variable, (own) => ({ ...own, type })) });
        return reasonOf(await commit!(studioAccessibleName('set', studioName('type')),
          { kind: 'structure', changes: [{ op: 'set_type', member: 'variable', id: key, type }] }));
      }),
    });
    const path = authoredPointer(['task', 'variables', key, 'value']);
    const projection = view.fields.find((field) => field.path === path);
    const sweep = projection?.sweep?.id;
    const value: FieldModel = projection ? {
      ...trialField(view, projection, studioName('value'), runs, {
        id: `value:${key}`,
        changed: changedAt(view, 'task', stored('value'), commit), source: view.origin(view.task_source),
        commit: commit && ((edit) => commit(studioAccessibleName('set', variableName(view, key, variable)), { kind: 'expression', path, edit })),
        selectedMembers: sweep ? runs?.values(sweep) : undefined,
        chooseMember: sweep && runs?.choose ? (member, extend) => runs.choose!(sweep, member, extend) : undefined,
      }),
      anchor: variableAnchor(key),
    } : rawField({ id: `value:${key}`, ...studioLabel('value'), value: '', type: { kind: 'readOnly' } });
    const countPath = authoredPointer(['task', 'variables', key, 'count']);
    const countProjection = variable.count ? view.fields.find((field) => field.path === countPath) : undefined;
    const count = variable.count ? countProjection ? trialField(view, countProjection, studioName('listCount'), runs, {
      id: `count:${key}`, help: 'listCount',
      changed: changedAt(view, 'task', stored('count'), commit),
      commit: commit && ((edit) => commit(studioAccessibleName('set', studioName('listCount')), { kind: 'expression', path: countPath, edit })),
    }) : rawField({ id: `count:${key}`, ...studioLabel('listCount'), value: '', type: { kind: 'readOnly' } }) : undefined;
    return {
      id: key, ...taskVariableName(view, key, variable), type: name, valueType: variable.type, typeChoice, value, count,
      level: levels.get(key) === 2 ? 'step' : 'trial', initializes: initializes(view, task, key, variable, commit, owner),
    };
  });
}

/**
 * The edits of the Variables table: those of a variable a Set entry adds (`owned`) store that entry's variables, and so
 * does Add while one entry is selected (`selected`); the rest edit the Task.
 */
export function variableEdits(task: StoredTaskDocument, commit?: Commit, owned: ReadonlyMap<string, Owner> = new Map(),
  selected?: EntryTask): VariableEdits {
  if (!commit) return {};
  const structure = async (name: string, change: Parameters<Commit>[1] & { kind: 'structure' }, removes?: boolean) =>
    reasonOf(await commit(name, change, removes));
  const named = (id: string) => task.variables[id]?.label;
  return {
    add: (name) => selected ? selected.write?.(studioName('addVariable'), { task_variables: {
      ...selected.variables,
      [freshKey(name, [...Object.keys(task.variables), ...Object.keys(selected.variables)])]: {
        label: name, type: { base: 'real', shape: [] }, value: 0,
      },
    } }) : structure(studioName('addVariable'), { kind: 'structure', changes: [{ op: 'add', member: 'variable', name }] }),
    rename: (id, name) => {
      const owner = owned.get(id);
      return owner ? owner.entry.write?.(studioAccessibleName('rename', named(id)),
        { task_variables: updated(owner.entry, owner.variable, (own) => ({ ...own, label: name })) })
        : structure(studioAccessibleName('rename', named(id)), { kind: 'structure', changes: [{ op: 'rename', member: 'variable', id, name }] });
    },
    remove: (id) => {
      const owner = owned.get(id);
      return owner ? owner.entry.write?.(studioAccessibleName('remove', named(id)), {
        task_variables: updated(owner.entry, owner.variable, () => undefined),
        task_links: Object.fromEntries(Object.entries(owner.entry.links).filter(([, variable]) => variable !== owner.variable)),
      }) : structure(studioAccessibleName('remove', named(id)),
        { kind: 'structure', changes: [{ op: 'remove', member: 'variable', id }] }, true);
    },
    move: (id, index) => structure(studioAccessibleName('move', named(id)),
      { kind: 'structure', changes: [{ op: 'move', member: 'variable', id, index }] }),
    list: (id, list) => structure(studioAccessibleName('set', studioName('listVariable')), { kind: 'structure', changes: [
      { op: 'set_variable_count', id, count: list ? { kind: 'literal', value: 2 } : null }] }),
  };
}

/** Where the Task view finds the Set entries the trials read: by a variable's origin, and the one the runs select. */
export interface TaskEntries {
  readonly of: (origin: SetVariableOrigin) => EntryTask | undefined;
  readonly selected?: EntryTask;
}

function useVariables(view: TrialView, commit?: Commit, runs?: TrialRuns, entries?: TaskEntries) {
  const catalog = useAuthoringCatalog();
  const task = 'variables' in view.task ? view.task : undefined;
  const types = catalog.data?.tasks.value_types ?? [];
  const owned = owners(view, entries?.of);
  return task && {
    task, owned, variables: variables(view, task, types, commit, runs, owned), unstarted: unstarted(view, task, types, commit),
  };
}

const entryWeight = (weight: WeightPart | StudioSetEntryParts | null): SetEntryWeight | undefined => weight ?? undefined;

/** How the Task view names and edits each Set a step uses in trials, by the use's axis. */
export interface TrialSetEdits {
  /** The displayed name of a Set document. */
  readonly setName: (set: string) => string;
  readonly weigh?: (axis: string) => TaskSet['weigh'];
  readonly sample?: (axis: string) => TaskSet['sample'];
}

/** The Sets the step uses in trials, as the service lists them, each with the Condition the service projects at its field. */
function trialSets(view: TrialView, { setName, weigh, sample }: TrialSetEdits, commit?: Commit, runs?: TrialRuns): TaskSet[] {
  return (view.set_fields ?? []).map(({ axis, set, sampling, entries }) => {
    const path = authoredPointer(['set_fields', axis, 'condition']);
    const projection = view.fields.find((field) => field.path === path);
    return {
      axis, set, name: setName(set), sampling: sampling.kind, weigh: weigh?.(axis), sample: sample?.(axis),
      condition: projection && trialField(view, projection, studioName('setCondition'), runs, {
        id: `condition:${axis}`, help: 'setCondition',
        commit: commit && ((edit) => commit(studioAccessibleName('set', studioName('setCondition')), { kind: 'expression', path, edit })),
      }),
      entries: [...entries.filter(({ entry }) => entry !== null), ...entries.filter(({ entry }) => entry === null)]
        .map(({ entry, label, weight, member_count, chance }) => ({
          id: entry, label: label ?? studioName('none'), weight: entryWeight(weight),
          ...chance != null && { chance }, ...member_count != null && { members: member_count },
        })),
    };
  });
}

/** The selected row of Variables or Sets: a variable, a Set entry (`entry:<key>`), or a use of a Set (`set:<axis>`). */
const selectedRow = (selected: string | undefined): TaskSelection | undefined => {
  const selection = selectionOf(selected);
  return selection?.kind === 'variable' || selection?.kind === 'entry' || selection?.kind === 'set' ? selection : undefined;
};

/** What the window selects in a trial step's Task view: an element of its document, or what its drawer's outline lists. */
function trialTaskSelection(selected: string | undefined): TaskSelection | OutlineSelection | undefined {
  const at = selected?.indexOf(':') ?? -1;
  if (!selected || at < 0) return undefined;
  const kind = selected.slice(0, at);
  return kind === 'trial' || kind === 'input' ? { kind, id: selected.slice(at + 1) } : selectionOf(selected);
}

/**
 * The Inspector of what is selected in a trial step's Task view. A selection without an Inspector of its own, a Set
 * entry, has none, as with nothing selected.
 */
export function trialTaskInspector({ view, commit, runs, entries, sets, uses, selected, shown }: {
  view: TrialView; commit?: Commit; runs?: TrialRuns; entries?: TaskEntries; sets: TrialSetEdits; uses: TaskSetUses;
  selected: string | undefined; shown?: TrialShown;
}): ReactNode {
  const selection = trialTaskSelection(selected);
  if (!selection) return undefined;
  switch (selection.kind) {
    case 'variable': return <TrialVariableInspector view={view} commit={commit} runs={runs} entries={entries} id={selection.id} />;
    case 'entry': return undefined;
    case 'set': {
      const set = trialSets(view, sets, commit, runs).find(({ axis }) => axis === selection.id);
      return set && <TaskSetInspector set={set} uses={uses} />;
    }
    case 'epoch': case 'end': case 'signal': case 'repeat': case 'cell':
      if ('variables' in view.task) return <TrialGridInspector view={view} commit={commit} runs={runs} selected={selected!} shown={shown} />;
      return selection.kind === 'epoch' || selection.kind === 'signal'
        ? <TrialTaskInspector view={view} commit={commit} selected={{ kind: selection.kind, id: selection.id }} shown={shown} /> : undefined;
    case 'trial': return <ValidationTrialInspector view={view} commit={commit} id={selection.id} />;
    case 'input': return <TrialTaskInspector view={view} commit={commit} selected={{ kind: 'input', id: selection.id }} shown={shown} />;
    default: return selection satisfies never;
  }
}

/** The Task view of a task document: Variables, and the grid of epochs and signals. */
export function TrialTaskDocument({ view, commit, runs, entries, selected, select, drawn, sets, uses }: {
  view: TrialView; commit?: Commit; runs?: TrialRuns; selected?: string; select(id: string): void;
  /** The Set entries the trials read, whose variables the table marks and whose edits they store. */
  entries?: TaskEntries;
  /** How the Sets the trials use are named and edited. */
  sets: TrialSetEdits;
  uses: TaskSetUses;
  /** Each variable's value in the trial the clock shows, by variable id, when that trial was drawn. */
  drawn?: Readonly<Record<string, string>>;
}) {
  const shown = useVariables(view, commit, runs, entries);
  if (!shown) return null;
  const row = selectedRow(selected);
  const used = trialSets(view, sets, commit, runs);
  const choose = (selection: TaskSelection) => select(`${selection.kind}:${selection.id}`);
  return <TaskDocumentBody variables={<TaskVariables variables={shown.variables}
    unstarted={shown.unstarted} selected={row}
    select={choose} edits={variableEdits(shown.task, commit, shown.owned, entries?.selected)}
    drawn={drawn} />}
    sets={(used.length > 0 || !!uses.add) && <TaskSets sets={used} uses={uses} selected={row} select={choose} />}
    grid={<TrialTaskGrid view={view} commit={commit} runs={runs} selected={selected} select={select} />}
    trials={<ValidationTrials view={view} commit={commit} selected={selected} select={select} />} />;
}

/** The Inspector of a task document's variable: its value with the value's parts, and its type. */
export function TrialVariableInspector({ view, commit, runs, entries, id }: {
  view: TrialView; commit?: Commit; runs?: TrialRuns; entries?: TaskEntries; id: string;
}) {
  const variable = useVariables(view, commit, runs, entries)?.variables.find((item) => item.id === id);
  return variable ? <VariableInspector variable={variable} /> : null;
}

/**
 * Why the step cannot read each task in the picker as it stands: the required model input it would leave unfed, by
 * the input's name.
 */
export function unfedTasks(view: TrialView): ReadonlyMap<string, string> {
  const inputs = new Map(view.inputs.map(({ address, name }) => [JSON.stringify(address), name]));
  const problemAt = (index: number) => {
    const problem = view.task_problems[index];
    if (!problem) throw new Error(`The Task view names problem ${index} of ${view.task_problems.length}`);
    return problem;
  };
  return new Map(view.tasks.flatMap(({ document, problem_indices }) => {
    const unfed = problem_indices.map(problemAt).find(({ path = [], model_address }) => path[0] === 'model' && path[1] === 'inputs' && model_address);
    const name = unfed && inputs.get(JSON.stringify(unfed.model_address));
    return name ? [[document, studioFormat('leavesUnfed', { name })] as const] : [];
  }));
}
