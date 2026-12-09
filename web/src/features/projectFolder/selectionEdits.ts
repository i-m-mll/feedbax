import {
  type InputBinding, type InputRole, type JsonValue, type ProjectValueEdit, type StepReference,
  type SelectedAxisValue, type SelectedAxisValueProblem, type Step, type StudioProjectWindowMapProblem,
  type StudioSavedTrainKey, type SubsetTerms, type TextSpan,
} from '@/generated/studioContracts';
import { authoredPointer } from './authoredEdits';
import { stepSelections } from './authoredInputs';
import { savedRunId, storedClauses } from './projectWindowPlan';

export type SelectionChange =
  | { kind: 'add'; reference: StepReference }
  /**
   * `reference` names a step, or an operation's output in an Analyze card. A reference that reads a checkpoint keeps
   * the checkpoint of the selection it replaces.
   */
  | { kind: 'replace'; index: number; reference: Pick<StepReference, 'step' | 'element' | 'product' | 'checkpoint'> }
  | { kind: 'remove'; index: number };

/**
 * The binding after `change`. A selection whose step changes keeps its checkpoint, when it still reads a step's
 * output, and drops its restriction, which names the old step's runs. A list of one is written as its one reference.
 */
export function changedSelections(selections: readonly StepReference[], change: SelectionChange): InputBinding {
  const next = change.kind === 'add' ? [...selections, change.reference]
    : change.kind === 'remove' ? selections.filter((_, index) => index !== change.index)
      : selections.map((reference, index) => index !== change.index ? reference : {
        ...change.reference,
        ...(reference.checkpoint != null && change.reference.checkpoint != null && change.reference.element == null &&
          { checkpoint: reference.checkpoint }),
      });
  return next.length === 1 ? next[0] : next;
}

/** The edit that binds `role` of a step whose inputs are `inputs` to `binding`. */
export function bindingEdit(
  inputs: Readonly<Record<string, unknown>> | null | undefined, role: string, binding: InputBinding,
): ProjectValueEdit {
  return {
    op: inputs && role in inputs ? 'replace' : 'add', path: authoredPointer(['inputs', role]), value: binding as JsonValue,
  };
}

/** An unconstrained selection has no rule to write. Explicit rank bindings can still name no ranks. */
export function authoredSubset(terms: SubsetTerms): SubsetTerms | undefined {
  return terms.rule || terms.clauses?.length || terms.bound_ranks != null ? terms : undefined;
}

export function withSubsetTerms(reference: StepReference, terms: SubsetTerms): StepReference {
  const { where: _where, ...source } = reference;
  const where = authoredSubset(terms);
  return where ? { ...source, where } : source;
}

/** A plan's problem on a run rule, and the characters of the saved rule it is about. */
export interface RuleProblem {
  readonly reason: string;
  readonly span?: TextSpan;
  /** The selected axis value the rule names that no longer exists, and the axis's values that do. */
  readonly value?: SelectedAxisValueProblem;
}

const ruleProblem = (problem: StudioProjectWindowMapProblem): RuleProblem =>
  ({ reason: problem.detail, ...problem.span && { span: problem.span }, ...problem.selection_value && { value: problem.selection_value } });

/**
 * `terms` with the missing value of `value`'s clause and axis replaced by `chosen`, or dropped where that clause already
 * wants `chosen`.
 */
export function replacedAxisValue(terms: SubsetTerms, value: SelectedAxisValueProblem, chosen: SelectedAxisValue): SubsetTerms {
  const clauses = terms.clauses ?? [];
  const clause = clauses[value.clause_index];
  if (!clause?.[value.axis]) throw new Error(`Selection has no clause ${value.clause_index} naming ${value.axis}.`);
  const values = clause[value.axis];
  const kept = values.flatMap((selected) => selected.id !== value.missing.id ? [selected]
    : values.some(({ id }) => id === chosen.id) ? [] : [chosen]);
  return { ...terms, clauses: storedClauses(clauses.map((each, index) =>
    index === value.clause_index ? { ...each, [value.axis]: kept } : each)) };
}

/** A selection's problems, each on the field its path names. */
export interface SelectionProblems {
  /** A problem of the selection that names neither its Runs nor its Checkpoint, on its picker. */
  readonly picker?: string;
  /** A problem at the selection's `where`, on its Runs field, with the term of the rule it is about. */
  readonly rule?: RuleProblem;
  /** A problem at the selection's `checkpoint`, or the role's when the role lists selections. */
  readonly checkpoint?: string;
  /** The runs the selection reads that cannot run, and keep runs of the step from running. */
  readonly blockedBy: readonly StudioSavedTrainKey[];
}

/** A problem's path in the planner's dotted form; the service reports some as JSON Pointers. */
const dotted = (path: string) => path.startsWith('/') ? path.slice(1).split('/').join('.') : path;

/**
 * The problems the plan reports on selection `index` of `role` of `step`, placed by path: under `inputs.<role>.<index>`,
 * or `inputs.<role>` when the role holds one reference rather than a list.
 */
export function selectionProblems(
  problems: readonly StudioProjectWindowMapProblem[], step: string, variant: string | null, role: string, index: number,
  listed: boolean,
): SelectionProblems {
  const own = listed ? `inputs.${role}.${index}` : `inputs.${role}`;
  const placed: { picker?: string; rule?: RuleProblem; checkpoint?: string; blockedBy: StudioSavedTrainKey[] } = { blockedBy: [] };
  for (const problem of problems) {
    if (problem.step !== step || (problem.variant !== null && problem.variant !== variant)) continue;
    const path = dotted(problem.path);
    const rest = path === own || path.startsWith(own + '.') ? path.slice(own.length)
      : listed && (path === `inputs.${role}.checkpoint` || path.startsWith(`inputs.${role}.checkpoint.`)) ? path.slice(`inputs.${role}`.length)
        : listed && index === 0 && path === `inputs.${role}` ? '' : undefined;
    if (rest === undefined) continue;
    if (problem.code === 'blocked_input') {
      if (problem.blocked_by && !placed.blockedBy.some((key) => savedRunId(key) === savedRunId(problem.blocked_by!))) {
        placed.blockedBy.push(problem.blocked_by);
      }
      continue;
    }
    if (rest === '.where' || rest.startsWith('.where.')) {
      placed.rule ??= ruleProblem(problem);
      continue;
    }
    placed[rest === '.checkpoint' || rest.startsWith('.checkpoint.') ? 'checkpoint' : 'picker'] ??= problem.detail;
  }
  return placed;
}

/** The problem the plan reports on the rule by which `step` keeps runs of its base. */
export function baseRuleProblem(
  problems: readonly StudioProjectWindowMapProblem[], step: string, variant: string | null,
): RuleProblem | undefined {
  const problem = problems.find((problem) => problem.step === step && (problem.variant === null || problem.variant === variant)
    && (dotted(problem.path) === 'base.where' || dotted(problem.path).startsWith('base.where.')));
  return problem && ruleProblem(problem);
}

/** The problem the plan reports on the rule of `step`'s sweep exception `id`. */
export function exceptionRuleProblem(
  problems: readonly StudioProjectWindowMapProblem[], step: string, variant: string | null, id: string,
): RuleProblem | undefined {
  const own = `sweep.exceptions.${id}.where`;
  const problem = problems.find((problem) => problem.step === step && (problem.variant === null || problem.variant === variant)
    && (dotted(problem.path) === own || dotted(problem.path).startsWith(own + '.')));
  return problem && ruleProblem(problem);
}

/** What each input of a step is, by the step and the input's name; undefined for an input the step does not declare. */
export type InputRoleOf = (step: Step, role: string) => InputRole | undefined;

/** Whether a role's members are Models, of which each run reads one, so that several fan the step out by an axis. */
const readsModels = (role: InputRole) => role.producers.some(({ product }) => product === 'checkpoint' || product === 'model');

/**
 * What a wire from step `source` to step `target` adds: a selection of `source` on the one input of `target` that
 * gathers `source`'s kind, and, for an input of Models, the axis that fans `target` out over its members. A target that
 * has no such input, or already reads `source` there, takes none.
 */
export function connection(
  steps: Readonly<Record<string, Step | null>> | null | undefined, source: string, target: string, roleOf: InputRoleOf,
): { role: string; edits: ProjectValueEdit[]; reads: string[] } | undefined {
  const from = steps?.[source];
  const to = steps?.[target];
  if (!from || !to || source === target) return undefined;
  const producer = (role: InputRole, step: Step | null | undefined) =>
    step ? role.producers.find(({ kind }) => kind === step.kind) : undefined;
  const roles = Object.entries(to.inputs ?? {}).flatMap(([name, binding]) => {
    const role = roleOf(to, name);
    return role?.gathers && producer(role, from) &&
      stepSelections(binding)?.every(({ step }) => producer(role, steps[step])) ? [{ name, role, binding }] : [];
  });
  if (roles.length !== 1) return undefined;
  const [{ name, role, binding }] = roles;
  const selections = stepSelections(binding)!;
  if (selections.some(({ step }) => step === source)) return undefined;
  const reference = producer(role, from)!.product === 'checkpoint'
    ? { step: source, checkpoint: selections.find(({ checkpoint }) => checkpoint != null)?.checkpoint ?? 'last' }
    : { step: source };
  const next = changedSelections(selections, { kind: 'add', reference });
  return {
    role: name,
    edits: [bindingEdit(to.inputs, name, next), ...readsModels(role) ? inputAxisEdits(to, name) : []],
    reads: [...new Set(stepSelections(next)!.map(({ step }) => step))],
  };
}

/** The edits that fan a step out over the members of its input `role`, when no axis does yet. */
export function inputAxisEdits(step: Step, role: string): ProjectValueEdit[] {
  const axes = step.sweep?.axes;
  if (Object.values(axes ?? {}).some((axis) => axis && 'input' in axis && axis.input === role)) return [];
  const axis = { input: role };
  if (!step.sweep) return [{ op: 'add', path: '/sweep', value: { axes: { [role]: axis } } }];
  if (!axes) return [{ op: 'add', path: '/sweep/axes', value: { [role]: axis } }];
  return [{ op: role in axes ? 'replace' : 'add', path: authoredPointer(['sweep', 'axes', role]), value: axis }];
}

/**
 * What removing the wire from step `source` to input `inputId` of step `reader` writes: the input without its
 * selection of `source`, unbound when that was its only selection. An input that does not select `source` has none.
 */
export function disconnection(
  steps: Readonly<Record<string, Step | null>> | null | undefined, source: string, reader: string, inputId: string,
): { role: string; edits: ProjectValueEdit[]; reads: string[] } | undefined {
  const to = steps?.[reader];
  const [role, position] = inputId.split('.');
  const selections = stepSelections(to?.inputs?.[role]);
  const index = position === undefined ? 0 : Number(position);
  if (!to || !selections || selections[index]?.step !== source) return undefined;
  const path = authoredPointer(['inputs', role]);
  if (selections.length === 1) return { role, edits: [{ op: 'remove', path }], reads: [] };
  const next = changedSelections(selections, { kind: 'remove', index });
  return { role, edits: [bindingEdit(to.inputs, role, next)], reads: [...new Set(stepSelections(next)!.map(({ step }) => step))] };
}
