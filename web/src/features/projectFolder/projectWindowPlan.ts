import { studioFormat, studioGuardReason, studioName, studioOpeningStage, studioOpeningStep, type StudioResultState } from '@/components/activity/studioVocabulary';
import { statusCounted } from '@/components/ui/StatusMark';
import {
  runResultState, type PlanEvaluationRecord, type PlanResultView, type PlanRunView, type PlanStepView, type PlanSweepValueView, type PlanSweepView, type PlanView,
} from '@/features/pipeline/planView';
import type {
  AxisSelectionClause, Project, SelectedAxisValue, StudioProjectWindowMapAxis, Refusal, StudioSavedLightResult,
  StudioBestRankGroup, StudioBoundBestSubject, StudioPlanSubset, StudioProjectSnapshot,
  StudioSavedTrainRuns, SubsetTerms,
} from '@/generated/studioContracts';
import { authoredSelections, type AuthoredSelection } from './authoredInputs';
import { documentPayload } from './documentPayload';
import { dependencyOrder } from '@/features/pipeline/stepOrder';
import { stepText } from '@/components/pipeline/mapGroups';
import type { RegionPending } from '@/components/activity/StudioRegion';
import { labelOf, nameIn, variantNames, type VariantNames } from './memberLabels';
import type { EvaluationResult, ShownMapRow, ShownPlan } from './shownPlan';
import { stepAddressId } from './planSteps';

export type SavedTrainRow = ShownPlan['rows'][number];

export function savedRunId({ variant, step, row }: SavedTrainRow['key']) {
  return JSON.stringify([variant, step, row]);
}

/** The key of the run whose ID is `id`. */
export function savedRunKey(id: string): SavedTrainRow['key'] {
  const [variant, step, row] = JSON.parse(id) as [string, string, string];
  return { variant, step, row };
}

/** The run's ID once its step is named `to`. */
export function renamedSavedRunId(id: string, to: string) {
  return savedRunId({ ...savedRunKey(id), step: to });
}

/** A step's runs that another step can read, and the step's axes, which name their values. */
export interface SourceRows {
  readonly rows: readonly ShownMapRow[];
  readonly axes: readonly StudioProjectWindowMapAxis[];
}

export function stepSourceRows(saved: ShownPlan, step: string, variant: string): SourceRows {
  return {
    rows: saved.window_map?.rows.filter(({ key, member_key }) =>
      key.step === step && key.variant === variant && member_key != null) ?? [],
    axes: saved.window_map?.steps.find(({ step_id, variant: shown }) => step_id === step && shown === variant)?.axes ?? [],
  };
}

type SourceCoordinate = ShownMapRow['coordinates'][string] |
  NonNullable<ShownMapRow['input_axes']>[string];

/** A picked value as a clause on its axis holds it: by its ID and its name under the axis. */
function pinValue(axes: readonly StudioProjectWindowMapAxis[], axis: string, coordinate: SourceCoordinate): SelectedAxisValue {
  const { value_id: id, label } = coordinate;
  const named = axes.find((item) => item.id === axis)?.values.find((value) => value.id === id)?.value_label;
  const value = 'value' in coordinate ? coordinate.value : null;
  return { id, label: named ?? label ?? (typeof value === 'number' || typeof value === 'boolean' || typeof value === 'string'
    ? String(value) : id) };
}

const compareIds = (left: string, right: string) => left < right ? -1 : left > right ? 1 : 0;

/** Pins a product of axis values if it matches the pick, else gives each picked row its own clause. */
export function selectedRowTerms({ rows, axes }: SourceRows, picked: ReadonlySet<string>): SubsetTerms | undefined {
  const members = rows.map(({ key, coordinates, input_axes }) =>
    ({ id: savedRunId(key), values: { ...coordinates, ...input_axes } as Record<string, SourceCoordinate> }));
  const selected = members.filter(({ id }) => picked.has(id));
  if (!selected.length || selected.length !== picked.size) return undefined;
  const others = members.filter(({ id }) => !picked.has(id));
  const matches = (values: Record<string, SourceCoordinate>, clause: AxisSelectionClause) => Object.entries(clause)
    .every(([axis, wanted]) => wanted.some(({ id }) => values[axis]?.value_id === id));
  const product: AxisSelectionClause = {};
  const names = new Set([
    ...rows.flatMap(({ coordinates }) => Object.keys(coordinates)),
    ...rows.flatMap(({ input_axes }) => Object.keys(input_axes ?? {})),
  ]);
  let outside = others;
  for (const axis of names) {
    const values = selected.map((member) => member.values[axis]);
    if (values.some((value) => value === undefined)) continue;
    const chosen = new Map(values.map((value) => [value.value_id, pinValue(axes, axis, value)]));
    const stillOutside = outside.filter((member) => chosen.has(member.values[axis]?.value_id));
    if (stillOutside.length === outside.length) continue;
    product[axis] = [...chosen.values()].sort((left, right) => compareIds(left.id, right.id));
    outside = stillOutside;
  }
  if (!outside.length) return Object.keys(product).length ? { clauses: storedClauses([product]) } : {};

  const clauses = selected.map(({ values }) =>
    Object.fromEntries(Object.entries(values).map(([axis, value]) => [axis, [pinValue(axes, axis, value)]])));
  if (clauses.some((clause) => others.some(({ values }) => matches(values, clause)))) return undefined;
  return { clauses: storedClauses(clauses) };
}

/** The runs of `rows` a choice of clauses reads: those any clause matches on every axis it names. */
export function clauseRuns(rows: readonly ShownMapRow[], clauses: readonly AxisSelectionClause[]): ReadonlySet<string> {
  return new Set(rows.filter(({ coordinates, input_axes }) => clauses.some((clause) => Object.entries(clause).every(([axis, wanted]) =>
    wanted.some(({ id }) => (input_axes?.[axis] ?? coordinates[axis])?.value_id === id)))).map(({ key }) => savedRunId(key)));
}

/** A clause in its stored order: axes by id, and each axis's values by id. */
function canonicalClause(clause: AxisSelectionClause): AxisSelectionClause {
  return Object.fromEntries(Object.keys(clause).sort(compareIds).map((axis) =>
    [axis, [...clause[axis]].sort((left, right) => compareIds(left.id, right.id))]));
}

const clauseKey = (clause: AxisSelectionClause) =>
  JSON.stringify(Object.entries(clause).map(([axis, values]) => [axis, values.map(({ id }) => id)]));

/** Clauses as they are stored: each in canonical order, equal ones once, and in order of their axes' and values' ids. */
export function storedClauses(clauses: readonly AxisSelectionClause[]): AxisSelectionClause[] {
  const stored = new Map(clauses.map(canonicalClause).map((clause) => [clauseKey(clause), clause]));
  return [...stored.keys()].sort(compareIds).map((key) => stored.get(key)!);
}

export function planVariants(saved: ShownPlan | undefined) {
  return saved?.window_map?.variants.map(({ id }) => id) ?? [...new Set(saved?.rows.map(({ key }) => key.variant))];
}

export function bestRankGroups(subset: StudioPlanSubset | null | undefined): readonly StudioBestRankGroup[] {
  if (subset?.rank_groups?.length) return subset.rank_groups;
  return subset?.ranks?.length ? [{ coordinates: {}, ranks: subset.ranks }] : [];
}

/** A clause as its line reads: each axis it constrains, with the values it wants. */
export function clauseText(clause: AxisSelectionClause) {
  return Object.entries(clause).map(([axis, values]) => `${axis}=${values.map(({ label }) => label).join(', ')}`).join(' ');
}

export function pinnedSelectionLabels(terms: SubsetTerms): string[] | undefined {
  const clauses = (terms.clauses ?? []).flatMap((clause) => Object.keys(clause).length ? [clauseText(clause)] : []);
  return clauses.length ? clauses : terms.bound_ranks?.map(({ key }) => key);
}

/** A clause as the plan's views name it: the labels of the values it wants. */
function clauseLabel(clause: AxisSelectionClause) {
  return Object.values(clause).map((values) => values.map(({ label }) => label).join(', ')).join(' · ');
}

/** A selection's terms as the plan's views name them: its rule as written, and its clauses. Bound ranks are its members. */
function subsetTerms(terms: SubsetTerms): string[] {
  return [
    ...terms.rule ? [terms.rule] : [],
    ...(terms.clauses ?? []).flatMap((clause) => Object.keys(clause).length ? [clauseLabel(clause)] : []),
  ];
}

type SavedResult = { request_id: string; job_id: string; validity?: PlanResultView['validity'] | null } | null | undefined;

function savedResult(result: SavedResult, notices: ShownPlan['notices']): PlanResultView[] {
  const notice = result && notices?.get(result.job_id);
  return result?.validity ? [{ requestId: result.request_id, jobId: result.job_id, validity: result.validity, ...notice ? { notice } : {} }] : [];
}

function evaluationRecord(result: EvaluationResult | null | undefined): PlanEvaluationRecord | undefined {
  if (!result) return undefined;
  const { trials, replicates, provenance, size_bytes } = result;
  return {
    trials, replicates: replicates ?? undefined, sizeBytes: size_bytes,
    span: provenance ? { startMs: Date.parse(provenance.started_at), endMs: Date.parse(provenance.ended_at) } : undefined,
  };
}

/** The results that decide what each run's status is shown as, by the run's ID. */
function runResults(plan: ShownPlan | undefined): (id: string) => PlanResultView[] {
  const map = plan?.window_map;
  const trains = new Map(plan?.rows.map((row) => [savedRunId(row.key), row]));
  const rows = new Map(map?.rows.map((row) => [savedRunId(row.key), row]));
  const evaluations = new Map(map?.evaluations?.map((row) => [savedRunId(row.key), row]));
  const elements = new Map<string, StudioSavedLightResult[]>();
  for (const element of map?.analysis_elements ?? []) {
    const results = element.requests.flatMap(({ result }) => result ? [result] : []);
    if (!results.length) continue;
    const id = savedRunId(element.key);
    elements.set(id, [...elements.get(id) ?? [], ...results]);
  }
  const notices = plan?.notices;
  return (id) => {
    const evaluation = evaluations.get(id);
    return [...new Map([
      ...savedResult(trains.get(id)?.result, notices),
      ...savedResult(evaluation?.result && { ...evaluation.result, request_id: evaluation.request_id }, notices),
      ...savedResult(rows.get(id)?.light?.result, notices),
      ...(elements.get(id) ?? []).flatMap((result) => savedResult(result, notices)),
    ].map((result) => [result.requestId, result])).values()];
  };
}

/** Each run of every variant with the status the window shows for it. */
export function shownStatuses(full: StudioSavedTrainRuns): readonly { key: SavedTrainRow['key']; state: StudioResultState }[] {
  const resultsOf = runResults(full);
  return (full.window_map?.rows ?? []).map(({ key, status }) =>
    ({ key, state: runResultState(status, resultsOf(savedRunId(key))) }));
}

/**
 * The value an optional axis gives the runs it keeps beside their copies: the axis's first mark, which the Service
 * lists and names with the copies. It is no value of the authored axis, so no edit names it.
 */
export const unvalued = '';

function optionalAxes(project: Project, step: string) {
  return Object.entries(project.steps?.[step]?.sweep?.axes ?? {}).flatMap(([axis, read]) =>
    read && 'optional' in read && read.optional ? [axis] : []);
}

/** The row an optional axis keeps beside the row with `value` on it: its id without that value. */
function keptRow(row: string, axis: string, value: string) {
  return row.split('--').filter((part) => part !== `${axis}=${value}`).join('--') || 'default';
}

/**
 * Whether the runs' values on `known` determine their value on `axis`; a run with no value on `axis` is not counted.
 * Unless `absent` is a value, a run with no value on one of `known` is told apart by nothing.
 */
function determined(axis: string, known: readonly string[], runs: readonly PlanRunView[], absent = false) {
  const by = new Map<string, string>();
  for (const { values } of runs) {
    const value = values[axis];
    if (value === undefined) continue;
    if (!absent && known.some((id) => values[id] === undefined)) return false;
    const key = JSON.stringify(known.map((id) => values[id] ?? null));
    if ((by.get(key) ?? value) !== value) return false;
    by.set(key, value);
  }
  return true;
}

/** An axis's name, its values by ID, and what it varies when the step authors it. */
type NamedAxis = {
  readonly label: string; readonly values: ReadonlyMap<string, PlanSweepValueView>;
  readonly kind?: StudioProjectWindowMapAxis['kind'];
};

/** An axis of a step's runs: one of their coordinates, the step that made each run's input, or an input's members. */
export type StepAxis = PlanSweepView & (
  | { readonly kind: 'coordinate' }
  | { readonly kind: 'step' }
  | { readonly kind: 'input'; readonly carries: ReadonlySet<string> }
);

/**
 * The step's axes as Studio draws them, so that each dimension is drawn once. Every coordinate is drawn but one an
 * input carries with a single value, which tells none of its members apart. An input's members are told apart first
 * by the coordinates they carry, then by the step that made them, and the input's own axis is drawn only when neither
 * does, as for a Best rank; a member that carries none of a coordinate is not told apart by it. An input axis that
 * varies one-to-one with an input axis already drawn, as those of zipped list inputs do, labels that axis's values
 * beside its own.
 */
export function drawnAxes(axes: readonly StepAxis[], runs: readonly PlanRunView[]): PlanSweepView[] {
  const carried = new Set(axes.flatMap((axis) => axis.kind === 'input' ? [...axis.carries] : []));
  const drawn = new Set(axes.flatMap((axis) =>
    axis.kind === 'coordinate' && !(carried.has(axis.id) && axis.values.length === 1) ? [axis.id] : []));
  const identifying: string[] = [];
  const steps = axes.filter((axis) => axis.kind === 'step');
  const joined = new Map<string, StepAxis[]>();
  function draw(axis: StepAxis) {
    drawn.add(axis.id);
    identifying.push(axis.id);
  }
  for (const axis of axes) {
    if (axis.kind !== 'input') continue;
    const known = [...[...axis.carries].filter((id) => drawn.has(id)), ...identifying];
    if (determined(axis.id, known, runs)) {
      const partner = identifying.find((id) => determined(id, [axis.id], runs) && determined(axis.id, [id], runs));
      if (partner) joined.set(partner, [...joined.get(partner) ?? [], axis]);
      continue;
    }
    for (const step of steps) {
      if (drawn.has(step.id) || determined(step.id, known, runs)) continue;
      draw(step);
      known.push(step.id);
    }
    if (!determined(axis.id, known, runs, true)) draw(axis);
  }
  for (const step of steps) if (!drawn.has(step.id) && !determined(step.id, [...drawn], runs)) draw(step);
  return axes.flatMap((axis): PlanSweepView[] => {
    if (!drawn.has(axis.id)) return [];
    const view = { id: axis.id, label: axis.label, values: axis.values, ...axis.reads && { reads: axis.reads } };
    const rest = joined.get(axis.id);
    if (!rest) return [view];
    return [{
      ...view,
      label: [axis, ...rest].map(({ label }) => label).join(' · '),
      values: axis.values.map((value) => {
        const run = runs.find(({ values }) => values[axis.id] === value.id);
        const others = rest.map((other) => other.values.find(({ id }) => id === run?.values[other.id]));
        return {
          id: value.id,
          label: [value.label, ...others.map((other) => other?.label ?? '')].join(' · '),
          valueLabel: [value.valueLabel, ...others.map((other) => other?.valueLabel ?? '')].join(' · '),
        };
      }),
    }];
  });
}

/** The Problems the plan reports at a step's authored sweep axis or anything in it, such as its Set or a value's target. */
export function axisProblems(
  map: ShownPlan['window_map'], step: string, axis: string, variant: string | null,
): Refusal[] {
  const at = `sweep.axes.${axis}`;
  return map?.problems.filter(({ at: { step: own, variant: scope, path } = {} }) => own === step &&
    (scope == null || scope === variant) && (path === at || !!path?.startsWith(at + '.'))) ?? [];
}

/** The axis naming the Train step that made each run's model, for an Evaluate step whose subject gathers several. */
const gatheredModelAxis = 'model';

/** The plan of `project`, whose variants label its members as `names` says, as `saved` plans it for `variant`. */
export function projectWindowPlan(
  project: Project, names: VariantNames, saved: ShownPlan | undefined, variant: string | null,
): PlanView {
  const map = saved?.window_map;
  const resultsOf = runResults(saved);
  const scope = variant ?? planVariants(saved)[0] ?? null;
  const evaluations = new Map(map?.evaluations?.map((row) => [savedRunId(row.key), row]));
  const subjectsByStep = new Map<string, Map<string, StudioBoundBestSubject>>();
  for (const evaluation of map?.evaluations ?? []) {
    if (evaluation.key.variant !== scope || !evaluation.bound_subject) continue;
    let subjects = subjectsByStep.get(evaluation.key.step);
    if (!subjects) subjectsByStep.set(evaluation.key.step, subjects = new Map());
    subjects.set(evaluation.bound_subject.key, evaluation.bound_subject);
  }
  const sourceRows = new Map(map?.rows.map((row) => [savedRunId(row.key), row]));
  const named = scope === null ? undefined : variantNames(names, scope);
  const stepLabel = (id: string) => named ? nameIn(named.steps, id) : labelOf(project.steps, id);
  /** A step named outside its group's frame: its group's path and its label. */
  const stepName = (id: string) => stepText(project.steps?.[id]?.group, stepLabel(id));
  const documentName = (id: string) => named ? nameIn(named.documents, id) : labelOf(project.documents, id);
  const rowName = (id: string) => {
    const row = sourceRows.get(id);
    if (!row) throw new Error(`The plan has no run ${id}.`);
    return row.name;
  };
  const stepSources = new Map(map?.steps.filter(({ variant }) => variant === scope).map(({ step_id, inputs }) =>
    [step_id, inputs.find(({ id }) => id === 'subject')?.source_step_id]));
  const train = new Map(saved?.rows.map((row) => [savedRunId(row.key), row]));
  /** The Train steps an Evaluate step's subject gathers from, when it gathers from several. */
  const gathered = new Map(map?.steps.filter(({ variant }) => variant === scope).flatMap(({ step_id, inputs }) => {
    const sources = new Set(inputs.filter(({ id }) => id === 'subject' || id.startsWith('subject.'))
      .map(({ source_step_id }) => source_step_id));
    return sources.size > 1 ? [[step_id, sources] as const] : [];
  }));
  /** The Train step that made each gathered Evaluate run's model, the run's `model` label. */
  const models = new Map((map?.edges ?? []).flatMap(({ from_key, to_key }) =>
    to_key.variant === scope && gathered.get(to_key.step)?.has(from_key.step)
      ? [[savedRunId(to_key), from_key.step] as const] : []));
  /** The Train steps each gathered input member's runs read. A run that cannot run has no edge, and reads what the others on its member do. */
  const memberModels = new Map<string, Set<string>>();
  const inputMembers = ({ key, input_axes }: ShownMapRow) => Object.entries(input_axes ?? {}).map(([axis, { axis_value }]) =>
    JSON.stringify([key.step, axis, axis_value]));
  for (const row of map?.rows ?? []) {
    const model = models.get(savedRunId(row.key));
    if (model === undefined) continue;
    for (const member of inputMembers(row)) memberModels.set(member, (memberModels.get(member) ?? new Set()).add(model));
  }
  const modelOf = (row: ShownMapRow) => models.get(savedRunId(row.key)) ?? inputMembers(row).flatMap((member) => {
    const read = memberModels.get(member);
    return read?.size === 1 ? [...read] : [];
  })[0];
  /** Each step's axes as the window map gathers them: each axis's name, and its values' names by ID. */
  const sweepsByStep = new Map(map?.steps.filter(({ variant }) => variant === scope).map(({ step_id, axes }) =>
    [step_id, new Map(axes?.map(({ id, name, values, kind }): [string, NamedAxis] => [id, { label: name, kind, values: new Map(values.map((value) =>
      [value.id, { id: value.id, label: value.name, valueLabel: value.value_label }])) }]))]));
  /** Each gathered Evaluate step's model axis, its Train steps' names by ID. */
  const modelsByStep = new Map<string, Map<string, string>>();
  const runsByStep = new Map<string, PlanRunView[]>();
  /** Each input axis of a step, with the coordinates its members carry. */
  const carriesByStep = new Map<string, Map<string, Set<string>>>();
  function addRun(step: string, run: PlanRunView) {
    const runs = runsByStep.get(step);
    if (runs) runs.push(run);
    else runsByStep.set(step, [run]);
  }
  function inputMemberGroups(
    subset: StudioPlanSubset,
    consumer: string,
    producer: string,
  ): NonNullable<PlanStepView['inputs'][number]['subset']>['memberGroups'] {
    const groups = bestRankGroups(subset);
    if (groups.length) {
      const sweeps = sweepsByStep.get(producer);
      return groups.map(({ coordinates, ranks }) => {
        const label = Object.entries(coordinates).map(([axis, value]) => {
          const named = sweeps?.get(axis)?.values.get(value);
          if (!named) throw new Error(`The plan names no value ${value} of ${producer}'s axis ${axis}.`);
          return named.label;
        }).join(' · ');
        return { label, members: ranks.map((id, index) => {
          const bound = subjectsByStep.get(consumer)?.get(id);
          const rank = index + 1;
          return { id, label: bound ? studioFormat('boundRankedMember', {
            rank, producer: rowName(savedRunId({ ...bound, step: producer })),
          }) : studioFormat('rankedMember', { rank }) };
        }) };
      });
    }
    return subset.members?.length ? [{ members: subset.members.map((key) => {
      const id = savedRunId(key);
      return { id, label: rowName(id) };
    }) }] : undefined;
  }
  const kept = new Map<string, Set<string>>();
  for (const row of map?.rows ?? []) {
    if (row.key.variant !== scope) continue;
    for (const axis of optionalAxes(project, row.key.step)) {
      const coordinate = row.coordinates[axis] ?? row.input_axes?.[axis];
      if (!coordinate) continue;
      const key = JSON.stringify([row.key.step, axis]);
      kept.set(key, (kept.get(key) ?? new Set()).add(keptRow(row.key.row, axis, coordinate.value_id)));
    }
  }
  for (const row of map?.rows ?? []) {
    if (row.key.variant !== scope) continue;
    const values: Record<string, string> = {};
    const model = modelOf(row);
    if (model !== undefined && !(gatheredModelAxis in row.coordinates)) {
      let entries = modelsByStep.get(row.key.step);
      if (!entries) modelsByStep.set(row.key.step, entries = new Map());
      entries.set(model, stepName(model));
      values[gatheredModelAxis] = model;
    }
    for (const [sweep, coordinate] of Object.entries(row.coordinates)) values[sweep] = coordinate.axis_value;
    for (const [axis, member] of Object.entries(row.input_axes ?? {})) {
      values[axis] = member.axis_value;
      let carried = carriesByStep.get(row.key.step);
      if (!carried) carriesByStep.set(row.key.step, carried = new Map());
      carried.set(axis, new Set([...carried.get(axis) ?? [], ...member.carries]));
    }
    for (const axis of optionalAxes(project, row.key.step)) {
      if (axis in row.coordinates || axis in (row.input_axes ?? {}) || !kept.get(JSON.stringify([row.key.step, axis]))?.has(row.key.row)) continue;
      values[axis] = unvalued;
    }
    const id = savedRunId(row.key);
    const training = train.get(id);
    const bound = evaluations.get(id)?.bound_subject;
    const sourceStep = stepSources.get(row.key.step);
    const producer = sourceStep && bound ? sourceRows.get(savedRunId({ ...bound, step: sourceStep })) : undefined;
    const change = training?.change ?? row.light?.changed ?? undefined;
    const acquiringFailed = row.status === 'failed' && row.opening_step === 'acquiring' && row.reason;
    const guard = row.status === 'failed' ? training?.attempts?.at(-1)?.guard : undefined;
    const [summary, ...openingErrors] = acquiringFailed ? acquiringFailed.split('\n') : [];
    const openingReason = row.status === 'starting' && row.opening_step
      ? studioFormat('runOpeningMachine', { stage: studioOpeningStage(row.opening_step) })
      : acquiringFailed ? studioFormat('runAcquisitionFailure', { reason: summary })
      : row.status === 'failed' && row.opening_step
        ? [studioOpeningStep(row.opening_step), row.reason].filter(Boolean).join(' · ')
        : undefined;
    const reason = openingReason ? openingReason
      : row.opening_step ? [studioOpeningStep(row.opening_step), row.reason].filter(Boolean).join(' · ')
      : guard ? studioGuardReason(guard)
      : row.reason ?? undefined;
    const evaluation = evaluations.get(id);
    const results = resultsOf(id);
    const rowProblems = map?.problems.filter(({ at = {} }) => at.step === row.key.step &&
      (at.variant == null || at.variant === row.key.variant) && (at.row == null || at.row === row.key.row));
    const blocking = rowProblems?.flatMap((problem) => problem.code === 'blocked_input' ? [problem.blocked_by] : [])[0];
    /** A run's own problems; the run it waits on is its link, `blockedBy`. */
    const problems = rowProblems?.filter(({ code }) => code !== 'blocked_input');
    addRun(row.key.step, {
      id, values, label: (producer ?? row).name, status: row.status, seen: row.seen, reason, variant: row.key.variant,
      onRun: row.on_run, liveTarget: row.live_target ?? undefined,
      problems,
      blockedBy: blocking ? { stepId: blocking.step, label: studioFormat('stepRun', {
        step: stepName(blocking.step),
        run: rowName(savedRunId(blocking)),
      }) } : undefined,
      change: change && row.status === 'stale' ? change : undefined,
      state: row.status && runResultState(row.status, results), results,
      openingReason,
      openingErrors: openingErrors.length ? openingErrors : undefined,
      failedOpening: row.status === 'failed' && !!row.opening_step || undefined,
      phase: row.phase ?? undefined,
      progress: row.progress ?? undefined,
      runningSinceMs: row.running_since_ms ?? undefined,
      collectionProgress: row.collection_progress ?? undefined,
      record: evaluationRecord(evaluation?.result ?? evaluation?.previous),
      keptBytes: evaluation?.kept_bytes ?? undefined,
    });
  }
  const steps = (map?.steps ?? []).filter((step) => step.variant === scope).map((projected): PlanStepView => {
    const { step_id: id, kind, group } = projected;
    const inputs = projected.inputs.map((input): PlanStepView['inputs'][number] => ({
      id: input.id, sourceStepId: input.source_step_id, sourceLabel: stepName(input.source_step_id),
      ...input.definition && { definition: true },
      subset: input.subset ? {
        ...input.subset,
        count: input.subset.count == null ? undefined : { chosen: input.subset.count, total: input.subset.total },
        terms: subsetTerms(input.subset.terms),
        ranked: !!input.subset.ranks?.length,
        memberGroups: inputMemberGroups(input.subset, id, input.source_step_id),
      } : undefined,
    }));
    const subjectGroups = inputs.find((input) => input.id === 'subject')?.subset?.memberGroups ?? [];
    const groupedLabels = new Map<string, string>();
    for (const { label, members } of subjectGroups) {
      if (!label) continue;
      for (const member of members) {
        groupedLabels.set(member.id, studioFormat('groupedRank', { group: label, rank: member.label }));
      }
    }
    const runs = runsByStep.get(id) ?? [];
    const labelled = groupedLabels.size ? runs.map((run) => {
      const rank = evaluations.get(run.id)?.subject_rank_key;
      const label = rank && groupedLabels.get(rank);
      return label ? { ...run, label } : run;
    }) : runs;
    const carries = carriesByStep.get(id);
    const modelAxis = modelsByStep.get(id);
    return {
      id, label: stepLabel(id), kind, group,
      documentIds: projected.document_ids,
      documentUses: projected.document_uses,
      ...projected.set_uses?.length && { setUses: projected.set_uses },
      inputs,
      ...projected.followed?.length && { followed: projected.followed },
      sweeps: drawnAxes([
        ...modelAxis ? [[gatheredModelAxis, { label: studioName('model'), values: new Map([...modelAxis].map(([model, name]) =>
          [model, { id: model, label: name, valueLabel: name }])) }] as const] : [],
        ...sweepsByStep.get(id) ?? [],
      ].map(([axis, { label, values, kind }]: readonly [string, NamedAxis]): StepAxis => {
        const read = project.steps?.[id]?.sweep?.axes?.[axis];
        const view = read && 'set' in read
          ? { id: axis, label: documentName(read.set), values: [...values.values()], reads: { kind: 'set', set: read.set } as const }
          : { id: axis, label, values: [...values.values()], ...kind === 'copies' && { reads: { kind } } };
        const carried = carries?.get(axis);
        return carried ? { ...view, kind: 'input', carries: carried }
          : axis === gatheredModelAxis && modelAxis ? { ...view, kind: 'step' } : { ...view, kind: 'coordinate' };
      }), labelled),
      runs: labelled,
      statusCounts: resultCounts(runs),
      ruleAxes: projected.axes && Object.fromEntries(projected.axes.map(({ id, values }) =>
        [id, Object.fromEntries(values.map((value) => [value.id, value.rule]))])),
      ...projected.axes?.some(({ optional }) => optional) && { optionalRuns: true as const },
    };
  });
  const edges = (map?.edges ?? []).filter(({ from_key, to_key }) => from_key.variant === scope && to_key.variant === scope)
    .map(({ from_key, to_key, settled }) => ({
      from: { stepId: from_key.step, runId: savedRunId(from_key) },
      to: { stepId: to_key.step, runId: savedRunId(to_key) },
      ...settled ? { settled: true as const } : {},
    }));
  return { steps: dependencyOrder(steps, edges), edges };
}

/** One revision's drawing: its plan, with the project and the names that plan was compiled from. */
export interface PlanSource {
  readonly plan: ShownPlan | undefined;
  readonly project: Project;
  readonly names: VariantNames;
}

/** A step pending in the drawn revision: how it is marked, and the drawing of another plan it is drawn from, if any. */
export interface PendingStep {
  readonly mark: RegionPending;
  readonly source?: PlanSource;
}

/**
 * What the window draws: one revision's plan without its pending steps, and each pending step, by `stepAddressId`.
 * A pending step with no source is drawn from its files by the caller.
 */
export interface DrawnPlan extends PlanSource {
  readonly pending: ReadonlyMap<string, PendingStep>;
}

/** Each source's view, by variant; a source is immutable, so its view is computed once. */
const sourceViews = new WeakMap<PlanSource, Map<string | null, PlanView>>();

function sourceView(source: PlanSource, variant: string | null): PlanView {
  let views = sourceViews.get(source);
  if (!views) sourceViews.set(source, views = new Map());
  let view = views.get(variant);
  if (!view) views.set(variant, view = projectWindowPlan(source.project, source.names, source.plan, variant));
  return view;
}

/** The plan `drawn` holds of `step` of `variant`: its source's while the step is pending, else its own. */
export function drawnStepPlan(drawn: DrawnPlan, variant: string | null, step: string | undefined): ShownPlan | undefined {
  const source = variant === null || step === undefined ? undefined : drawn.pending.get(stepAddressId(variant, step))?.source;
  return (source ?? drawn).plan;
}

/**
 * The view of `drawn` for `variant`: its own plan's, joined with each pending step's view in the plan it is drawn
 * from, and the edges into that step there. Such a step keeps its label and group from the drawn revision's files.
 */
export function drawnPlanView(drawn: DrawnPlan, variant: string | null): PlanView {
  const scope = variant ?? planVariants(drawn.plan)[0] ?? null;
  const own = sourceView(drawn, scope);
  if (scope === null || !drawn.pending.size) return own;
  const sources = new Set([...drawn.pending.values()].flatMap(({ source }) => source ? [source] : []));
  if (!sources.size) return own;
  const named = variantNames(drawn.names, scope);
  const steps = [...own.steps];
  const edges = [...own.edges];
  for (const source of sources) {
    const view = sourceView(source, scope);
    const taken = new Set(view.steps.flatMap(({ id }) =>
      drawn.pending.get(stepAddressId(scope, id))?.source === source ? [id] : []));
    for (const step of view.steps) {
      if (taken.has(step.id)) steps.push({ ...step, label: nameIn(named.steps, step.id), group: drawn.project.steps?.[step.id]?.group });
    }
    edges.push(...view.edges.filter(({ to }) => taken.has(to.stepId)));
  }
  return { steps: dependencyOrder(steps, edges), edges };
}

/** The step's runs by state, of those that count; none while any run's results are unread. */
function resultCounts(runs: readonly PlanRunView[]): PlanStepView['statusCounts'] {
  const counts: Partial<Record<StudioResultState, number>> = {};
  for (const { state } of runs) {
    if (state === undefined) return undefined;
    if (statusCounted(state)) counts[state] = (counts[state] ?? 0) + 1;
  }
  return counts;
}

/** A selection as its file writes it, with no count of the runs it chooses, which only the plan knows. */
function authoredInput(
  { project, composed }: Pick<StudioProjectSnapshot, 'project' | 'composed'>, { id, reference }: AuthoredSelection,
): PlanStepView['inputs'][number] {
  const { step, where } = reference;
  const terms = where && 'subset' in where
    ? documentPayload(project.documents, composed, where.subset) as SubsetTerms | undefined : where;
  return {
    id, sourceStepId: step, sourceLabel: stepText(project.steps?.[step]?.group, labelOf(project.steps, step)), subset: terms ? { terms: subsetTerms(terms) } : undefined,
  };
}

/**
 * `plan`, read from `planned` (an earlier revision, or the saved one while it has no plan), with the steps and
 * connections of `saved`. A step the plan does not hold yet is drawn from the files, without runs, and one `saved`
 * removed is not drawn. A step the plan does hold has its inputs, but for each selection whose step was changed, added
 * or removed since `planned`.
 */
export function withAuthoredSteps(
  plan: PlanView, planned: Project, saved: Pick<StudioProjectSnapshot, 'project' | 'composed'>,
): PlanView {
  const { project } = saved;
  const authored = project.steps ?? {};
  const held = new Set(plan.steps.map(({ id }) => id));
  const disconnected = new Set<string>();
  const pair = (from: string, to: string) => JSON.stringify([from, to]);
  const kept = plan.steps.filter(({ id }) => id in authored).map((step) => {
    const sources = (selections: readonly AuthoredSelection[]) => new Map(selections.map(({ id, reference }) => [id, reference.step]));
    const selections = authoredSelections(project, step.id);
    const before = sources(authoredSelections(planned, step.id));
    const now = sources(selections);
    const changed = new Set([...before.keys(), ...now.keys()].filter((id) => before.get(id) !== now.get(id)));
    if (!changed.size) return step;
    const inputs = [
      ...step.inputs.filter(({ id }) => !changed.has(id)),
      ...selections.filter(({ id }) => changed.has(id)).map((selection) => authoredInput(saved, selection)),
    ];
    for (const { sourceStepId: source } of step.inputs) {
      if (source && !inputs.some(({ sourceStepId }) => sourceStepId === source)) disconnected.add(pair(source, step.id));
    }
    return { ...step, inputs };
  });
  const added = Object.entries(authored).filter(([id]) => !held.has(id)).map(([id, step]): PlanStepView => ({
    id, label: labelOf(authored, id), kind: step.kind, group: step.group, sweeps: [], runs: [], statusCounts: {},
    inputs: authoredSelections(project, id).map((selection) => authoredInput(saved, selection)),
  }));
  const edges = plan.edges.filter(({ from, to }) =>
    from.stepId in authored && to.stepId in authored && !disconnected.has(pair(from.stepId, to.stepId)));
  return { steps: dependencyOrder([...kept, ...added], edges), edges };
}
