import { replaceEqualDeep } from '@tanstack/react-query';
import { studioFormat, studioGuardReason, studioName, studioOpeningStage, studioOpeningStep, type StudioResultState } from '@/components/activity/studioVocabulary';
import { statusCounted } from '@/components/ui/StatusMark';
import {
  runResultState, type PlanEvaluationRecord, type PlanResultView, type PlanRunView, type PlanStepView, type PlanSweepValueView, type PlanSweepView, type PlanView,
} from '@/features/pipeline/planView';
import type {
  AxisSelectionClause, Project, SelectedAxisValue, StudioProjectWindowMapAxis, Refusal, StudioSavedLightResult,
  StudioBestRankGroup, StudioPlanSubset, StudioProjectSnapshot, StudioSavedTrainRuns, SubsetTerms, VersionNotice,
} from '@/generated/studioContracts';
import { authoredSelections, type AuthoredSelection } from './authoredInputs';
import { documentPayload } from './documentPayload';
import { dependencyOrder } from '@/features/pipeline/stepOrder';
import { stepText } from '@/components/pipeline/mapGroups';
import type { RegionPending } from '@/components/activity/StudioRegion';
import { labelOf, nameIn, variantNames, type VariantNames } from './memberLabels';
import { ofShare, savedRunId, sharesOf, type ShownShare } from './planShares';
import { stepAddressId } from './planSteps';
import type { EvaluationResult, ShownMapRow, ShownPlan } from './shownPlan';

export type SavedTrainRow = ShownPlan['rows'][number];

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
  const map = sharesOf(saved).steps.get(stepAddressId(variant, step))?.map;
  return { rows: map?.rows.filter(({ member_key }) => member_key != null) ?? [], axes: map?.steps[0]?.axes ?? [] };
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

type NoticeOf = (job: string) => VersionNotice | undefined;

function savedResult(result: SavedResult, noticeOf: NoticeOf): PlanResultView[] {
  const notice = result?.validity ? noticeOf(result.job_id) : undefined;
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

/** The results that decide what each run of a step's status is shown as, by the run's ID; `noticeOf` reads a job's. */
function runResults({ rows: trained, map }: ShownShare, noticeOf: NoticeOf): (id: string) => PlanResultView[] {
  const trains = new Map(trained.map((row) => [savedRunId(row.key), row]));
  const rows = new Map(map.rows.map((row) => [savedRunId(row.key), row]));
  const evaluations = new Map(map.evaluations.map((row) => [savedRunId(row.key), row]));
  const elements = new Map<string, StudioSavedLightResult[]>();
  for (const element of map.analysis_elements) {
    const results = element.requests.flatMap(({ result }) => result ? [result] : []);
    if (!results.length) continue;
    const id = savedRunId(element.key);
    elements.set(id, [...elements.get(id) ?? [], ...results]);
  }
  return (id) => {
    const evaluation = evaluations.get(id);
    return [...new Map([
      ...savedResult(trains.get(id)?.result, noticeOf),
      ...savedResult(evaluation?.result && { ...evaluation.result, request_id: evaluation.request_id }, noticeOf),
      ...savedResult(rows.get(id)?.light?.result, noticeOf),
      ...(elements.get(id) ?? []).flatMap((result) => savedResult(result, noticeOf)),
    ].map((result) => [result.requestId, result])).values()];
  };
}

const shareStatuses = ofShare((share) => {
  const resultsOf = runResults(share, () => undefined);
  return share.map.rows.map(({ key, status }) => ({ key, state: runResultState(status!, resultsOf(savedRunId(key))) }));
});

/** Each run of every variant with the status the window shows for it. */
export function shownStatuses(full: StudioSavedTrainRuns): readonly { key: SavedTrainRow['key']; state: StudioResultState }[] {
  return [...sharesOf(full).steps.values()].flatMap(shareStatuses);
}

/**
 * The value an optional axis gives the runs it keeps beside their copies: the axis's first mark, which the Service
 * lists and names with the copies. It is no value of the authored axis, so no edit names it.
 */
export const unvalued = '';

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
export function axisProblems(plan: ShownPlan | undefined, step: string, axis: string, variant: string | null): readonly Refusal[] {
  if (!plan) return [];
  const { header, steps } = sharesOf(plan);
  const at = `sweep.axes.${axis}`;
  return [...header.problems, ...variant === null ? [] : steps.get(stepAddressId(variant, step))?.map.problems ?? []]
    .filter(({ at: { step: own, variant: scope, path } = {} }) => own === step &&
      (scope == null || scope === variant) && (path === at || !!path?.startsWith(at + '.')));
}

/** The axis naming the Train step that made each run's model, for an Evaluate step whose subject gathers several. */
const gatheredModelAxis = 'model';

/** What a step's view reads besides the step's own share, each by its name; equal answers are one value. */
interface PlanLookups {
  stepLabel(step: string): string;
  /** A step named outside its group's frame: its group's path and its label. */
  stepName(step: string): string;
  documentName(document: string): string;
  /** The name of run `id`, a `savedRunId`, of the step whose `stepAddressId` is `step`. */
  runName(step: string, id: string): string | undefined;
  /** The name of a step's axis value. */
  valueName(step: string, axis: string, value: string): string | undefined;
  notice(job: string): VersionNotice | undefined;
  authoredAxes(step: string): NonNullable<NonNullable<Project['steps']>[string]['sweep']>['axes'] | undefined;
  /** The Problems on the step that name no variant, as JSON. */
  sharedProblems(step: string): string;
  /** Whether the variant names step `step`. */
  knows(step: string): boolean;
}

const runNames = ofShare(({ map }) => new Map(map.rows.map(({ key, name }) => [savedRunId(key), name])));
const axisValues = ofShare(({ map }) => new Map(map.steps[0]?.axes?.map(({ id, values }) =>
  [id, new Map(values.map((value) => [value.id, value.name]))])));

function planLookups(project: Project, names: VariantNames, saved: ShownPlan, scope: string): PlanLookups {
  const { header, steps } = sharesOf(saved);
  const named = variantNames(names, scope);
  const stepLabel = (id: string) => nameIn(named.steps, id);
  return {
    stepLabel, stepName: (id) => stepText(project.steps?.[id]?.group, stepLabel(id)),
    documentName: (id) => nameIn(named.documents, id),
    runName: (step, id) => {
      const share = steps.get(step);
      return share && runNames(share).get(id);
    },
    valueName: (step, axis, value) => {
      const share = steps.get(stepAddressId(scope, step));
      return share && axisValues(share).get(axis)?.get(value);
    },
    notice: (job) => saved.notices?.get(job),
    authoredAxes: (id) => project.steps?.[id]?.sweep?.axes,
    sharedProblems: (id) => {
      const shared = header.problems.filter(({ at }) => at?.step === id && at.variant == null);
      return shared.length ? JSON.stringify(shared) : '';
    },
    knows: (id) => named.steps[id] !== undefined,
  };
}

type Lookup = { readonly name: keyof PlanLookups; readonly args: readonly string[]; readonly answer: unknown };
const asked = (lookups: PlanLookups, { name, args }: Pick<Lookup, 'name' | 'args'>) =>
  (lookups[name] as (...args: readonly string[]) => unknown)(...args);

/** `lookups`, noting in `made` what is asked of it and what it answers, each question once. */
function noting(lookups: PlanLookups, made: Map<string, Lookup>): PlanLookups {
  return Object.fromEntries((Object.keys(lookups) as (keyof PlanLookups)[]).map((name) => [name, (...args: string[]) => {
    const question = [name, ...args].join('\n');
    let lookup = made.get(question);
    if (!lookup) made.set(question, lookup = { name, args, answer: asked(lookups, { name, args }) });
    return lookup.answer;
  }])) as unknown as PlanLookups;
}

interface StepDrawing {
  readonly step: PlanStepView;
  /** The edges into the step. */
  readonly edges: PlanView['edges'];
}

/** Each share's drawing, with what it read of the rest of the plan: it stands while that is answered the same. */
const drawings = new WeakMap<ShownShare, StepDrawing & { readonly lookups: readonly Lookup[]; readonly earlier: boolean }>();

/**
 * The views a window has drawn. A step whose share and whose names are unchanged keeps its view, the same object, and
 * a step drawn again keeps the views of its runs that came out equal, so a component draws only what differs.
 */
export class PlanViews {
  private steps = new Map<string, StepDrawing>();
  private plans = new Map<string, { readonly parts: readonly StepDrawing[]; readonly view: PlanView }>();

  /** The drawing of `share`, a step of the plan `lookups` reads, or of an earlier revision when `earlier`. */
  step(share: ShownShare, lookups: PlanLookups, earlier = false): StepDrawing {
    const held = drawings.get(share);
    if (held?.earlier === earlier && held.lookups.every((lookup) => asked(lookups, lookup) === lookup.answer)) return held;
    const made = new Map<string, Lookup>();
    const drawn = stepDrawing(share, noting(lookups, made), earlier);
    const { id } = drawn.step;
    const { step, edges } = replaceEqualDeep(this.steps.get(id), drawn) as StepDrawing;
    const drawing = { step, edges, lookups: [...made.values()], earlier };
    this.steps.set(id, drawing);
    drawings.set(share, drawing);
    return drawing;
  }

  /** The plan of `parts`, in dependency order; `of` names the plan among those drawn at once. */
  plan(of: string, parts: readonly StepDrawing[]): PlanView {
    const held = this.plans.get(of);
    const sameLength = held?.parts.length === parts.length;
    if (sameLength && parts.every(({ step, edges }, at) => step === held.parts[at].step && edges === held.parts[at].edges)) return held.view;
    const edges = sameLength && parts.every((part, at) => part.edges === held.parts[at].edges)
      ? held.view.edges : parts.flatMap((part) => part.edges);
    const placed = sameLength && edges === held.view.edges && parts.every(({ step }, at) => {
      const was = held.parts[at].step;
      return step.id === was.id && step.label === was.label && step.inputs === was.inputs;
    });
    const byId = placed ? new Map(parts.map(({ step }) => [step.id, step])) : undefined;
    const view = {
      steps: byId ? held!.view.steps.map(({ id }) => byId.get(id)!) : dependencyOrder(parts.map(({ step }) => step), edges), edges,
    };
    this.plans.set(of, { parts, view });
    return view;
  }
}

/**
 * The plan of `project`, whose variants label its members as `names` says, as `saved` plans it for `variant`. `views`
 * holds what the window drew before.
 */
export function projectWindowPlan(
  project: Project, names: VariantNames, saved: ShownPlan | undefined, variant: string | null, views = new PlanViews(), of = '',
): PlanView {
  return views.plan(of, planDrawings(project, names, saved, variant, views));
}

function planDrawings(
  project: Project, names: VariantNames, saved: ShownPlan | undefined, variant: string | null, views: PlanViews,
  earlier: (id: string) => boolean = () => false,
): readonly StepDrawing[] {
  const scope = variant ?? planVariants(saved)[0] ?? null;
  if (!saved || scope === null) return [];
  const lookups = planLookups(project, names, saved, scope);
  // A step the saved revision has removed, still held from an earlier one, is not drawn.
  return [...sharesOf(saved).steps].flatMap(([id, share]) => {
    const [step] = share.map.steps;
    return step?.variant === scope && lookups.knows(step.step_id) ? [views.step(share, lookups, earlier(id))] : [];
  });
}

/**
 * The view of one step and of the edges into it, from its share and what `plan` answers of the rest. A step of an
 * earlier revision, still pending in this one, draws no reference to a step or run this revision does not have.
 */
function stepDrawing(share: ShownShare, plan: PlanLookups, earlier = false): StepDrawing {
  const { map } = share;
  const [projected] = map.steps;
  const { step_id: id, variant: scope, kind, group } = projected;
  const resultsOf = runResults(share, plan.notice);
  const evaluations = new Map(map.evaluations.map((row) => [savedRunId(row.key), row]));
  const subjects = new Map(map.evaluations.flatMap(({ bound_subject: subject }) => subject ? [[subject.key, subject] as const] : []));
  const knownRun = (key: SavedTrainRow['key']) => plan.knows(key.step)
    ? plan.runName(stepAddressId(key.variant, key.step), savedRunId(key)) : undefined;
  const rowName = (key: SavedTrainRow['key']) => {
    const name = knownRun(key);
    if (name === undefined) throw new Error(`The plan has no run ${savedRunId(key)}.`);
    return name;
  };
  const sourceStep = projected.inputs.find((input) => input.id === 'subject')?.source_step_id;
  const train = new Map(share.rows.map((row) => [savedRunId(row.key), row]));
  /** The Train steps an Evaluate step's subject gathers from, when it gathers from several. */
  const sources = new Set(projected.inputs.filter((input) => input.id === 'subject' || input.id.startsWith('subject.'))
    .map(({ source_step_id }) => source_step_id));
  /** The Train step that made each gathered Evaluate run's model, the run's `model` label. */
  const models = new Map(sources.size < 2 ? [] : map.edges.flatMap(({ from_key, to_key }) =>
    sources.has(from_key.step) ? [[savedRunId(to_key), from_key.step] as const] : []));
  /** The Train steps each gathered input member's runs read. A run that cannot run has no edge, and reads what the others on its member do. */
  const memberModels = new Map<string, Set<string>>();
  const inputMembers = ({ input_axes }: ShownMapRow) => Object.entries(input_axes ?? {}).map(([axis, { axis_value }]) =>
    JSON.stringify([axis, axis_value]));
  if (models.size) for (const row of map.rows) {
    const model = models.get(savedRunId(row.key));
    if (model === undefined) continue;
    for (const member of inputMembers(row)) memberModels.set(member, (memberModels.get(member) ?? new Set()).add(model));
  }
  const modelOf = (row: ShownMapRow) => !models.size ? undefined : models.get(savedRunId(row.key)) ?? inputMembers(row).flatMap((member) => {
    const read = memberModels.get(member);
    return read?.size === 1 ? [...read] : [];
  })[0];
  const sweeps = new Map(projected.axes?.map(({ id: axis, name, values, kind }): [string, NamedAxis] => [axis, { label: name, kind, values: new Map(values.map((value) =>
    [value.id, { id: value.id, label: value.name, valueLabel: value.value_label }])) }]));
  function inputMemberGroups(
    subset: StudioPlanSubset, producer: string,
  ): NonNullable<PlanStepView['inputs'][number]['subset']>['memberGroups'] {
    const groups = bestRankGroups(subset);
    if (groups.length) {
      return groups.map(({ coordinates, ranks }) => {
        const label = Object.entries(coordinates).map(([axis, value]) => {
          const named = plan.valueName(producer, axis, value);
          if (named === undefined) throw new Error(`The plan names no value ${value} of ${producer}'s axis ${axis}.`);
          return named;
        }).join(' · ');
        return { label, members: ranks.map((key, index) => {
          const bound = subjects.get(key);
          const rank = index + 1;
          const named = bound && (earlier ? knownRun : rowName)({ variant: bound.variant, row: bound.row, step: producer });
          return { id: key, label: named !== undefined ? studioFormat('boundRankedMember', { rank, producer: named })
            : studioFormat('rankedMember', { rank }) };
        }) };
      });
    }
    const members = subset.members?.flatMap((key) => {
      const label = earlier ? knownRun(key) : rowName(key);
      return label === undefined ? [] : [{ id: savedRunId(key), label }];
    });
    return members?.length ? [{ members }] : undefined;
  }
  const authoredAxes = plan.authoredAxes(id);
  const optional = Object.entries(authoredAxes ?? {}).flatMap(([axis, read]) => read && 'optional' in read && read.optional ? [axis] : []);
  const kept = new Map(optional.map((axis) => [axis, new Set(map.rows.flatMap((row) => {
    const coordinate = row.coordinates[axis] ?? row.input_axes?.[axis];
    return coordinate ? [keptRow(row.key.row, axis, coordinate.value_id)] : [];
  }))]));
  /** The gathered Evaluate step's model axis, its Train steps' names by ID. */
  const modelAxis = new Map<string, string>();
  /** Each input axis of the step, with the coordinates its members carry. */
  const carries = new Map<string, Set<string>>();
  const shared = plan.sharedProblems(id);
  const stepProblems = [...shared ? JSON.parse(shared) as Refusal[] : [], ...map.problems];
  const inputs = projected.inputs.filter((input) => !earlier || plan.knows(input.source_step_id)).map((input): PlanStepView['inputs'][number] => ({
    id: input.id, sourceStepId: input.source_step_id, sourceLabel: plan.stepName(input.source_step_id),
    ...input.definition && { definition: true },
    subset: input.subset ? {
      ...input.subset,
      count: input.subset.count == null ? undefined : { chosen: input.subset.count, total: input.subset.total },
      terms: subsetTerms(input.subset.terms),
      ranked: !!input.subset.ranks?.length,
      memberGroups: inputMemberGroups(input.subset, input.source_step_id),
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
  const runs = map.rows.map((row): PlanRunView => {
    const values: Record<string, string> = {};
    const model = modelOf(row);
    if (model !== undefined && !(gatheredModelAxis in row.coordinates) && (!earlier || plan.knows(model))) {
      modelAxis.set(model, plan.stepName(model));
      values[gatheredModelAxis] = model;
    }
    for (const [sweep, coordinate] of Object.entries(row.coordinates)) values[sweep] = coordinate.axis_value;
    for (const [axis, member] of Object.entries(row.input_axes ?? {})) {
      values[axis] = member.axis_value;
      let carried = carries.get(axis);
      if (!carried) carries.set(axis, carried = new Set());
      for (const coordinate of member.carries) carried.add(coordinate);
    }
    for (const axis of optional) {
      if (axis in row.coordinates || axis in (row.input_axes ?? {}) || !kept.get(axis)?.has(row.key.row)) continue;
      values[axis] = unvalued;
    }
    const run = savedRunId(row.key);
    const training = train.get(run);
    const evaluation = evaluations.get(run);
    const bound = evaluation?.bound_subject;
    const producer = sourceStep && bound
      ? plan.runName(stepAddressId(bound.variant, sourceStep), savedRunId({ variant: bound.variant, row: bound.row, step: sourceStep })) : undefined;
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
    const results = resultsOf(run);
    const rowProblems = stepProblems.filter(({ at }) => at?.row == null || at.row === row.key.row);
    const blocking = rowProblems.flatMap((problem) => problem.code === 'blocked_input' &&
      (!earlier || knownRun(problem.blocked_by) !== undefined) ? [problem.blocked_by] : [])[0];
    /** A run's own problems; the run it waits on is its link, `blockedBy`. */
    const problems = rowProblems.filter(({ code }) => code !== 'blocked_input');
    const rank = evaluation?.subject_rank_key;
    return {
      id: run, values, label: rank && groupedLabels.get(rank) || (producer ?? row.name), status: row.status, seen: row.seen, reason, variant: row.key.variant,
      onRun: row.on_run, liveTarget: row.live_target ?? undefined,
      problems,
      blockedBy: blocking ? { stepId: blocking.step, label: studioFormat('stepRun', {
        step: plan.stepName(blocking.step), run: rowName(blocking),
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
    };
  });
  const view: PlanStepView = {
    id, label: plan.stepLabel(id), kind, group,
    documentIds: projected.document_ids,
    documentUses: projected.document_uses,
    ...projected.set_uses?.length && { setUses: projected.set_uses },
    inputs,
    ...projected.followed?.length && { followed: projected.followed },
    sweeps: drawnAxes([
      ...modelAxis.size ? [[gatheredModelAxis, { label: studioName('model'), values: new Map([...modelAxis].map(([model, name]) =>
        [model, { id: model, label: name, valueLabel: name }])) }] as const] : [],
      ...sweeps,
    ].map(([axis, { label, values, kind }]: readonly [string, NamedAxis]): StepAxis => {
      const read = authoredAxes?.[axis];
      const view = read && 'set' in read
        ? { id: axis, label: plan.documentName(read.set), values: [...values.values()], reads: { kind: 'set', set: read.set } as const }
        : { id: axis, label, values: [...values.values()], ...kind === 'copies' && { reads: { kind } } };
      const carried = carries.get(axis);
      return carried ? { ...view, kind: 'input', carries: carried }
        : axis === gatheredModelAxis && modelAxis.size ? { ...view, kind: 'step' } : { ...view, kind: 'coordinate' };
    }), runs),
    runs: runs,
    statusCounts: resultCounts(runs),
    ruleAxes: projected.axes && Object.fromEntries(projected.axes.map(({ id, values }) =>
      [id, Object.fromEntries(values.map((value) => [value.id, value.rule]))])),
    ...projected.axes?.some(({ optional }) => optional) && { optionalRuns: true as const },
  };
  const edges = map.edges.filter(({ from_key }) => from_key.variant === scope).map(({ from_key, to_key, settled }) => ({
    from: { stepId: from_key.step, runId: savedRunId(from_key) },
    to: { stepId: to_key.step, runId: savedRunId(to_key) },
    ...settled ? { settled: true as const } : {},
  }));
  return { step: view, edges };
}

/** A step pending in the drawn revision: drawn from an earlier revision (`earlier`), or from no compile of its own (`first`). */
export interface PendingStep {
  readonly mark: RegionPending;
}

/**
 * What the window draws: a plan, with the project and names of the saved revision, and its pending steps by
 * `stepAddressId`. A pending step the plan does not hold is drawn from its files by the caller.
 */
export interface DrawnPlan {
  readonly plan: ShownPlan | undefined;
  readonly project: Project;
  readonly names: VariantNames;
  readonly pending: ReadonlyMap<string, PendingStep>;
}

/** Each step's last patched view: a step patched the same again is the same view. */
const patchedViews = new WeakMap<PlanStepView, { readonly patch: string; readonly view: PlanStepView }>();

/** `step` with the members of `patch` that differ from its own; `step` itself when none does. */
export function patchedStep(step: PlanStepView, patch: Partial<PlanStepView>): PlanStepView {
  const changed = (Object.keys(patch) as (keyof PlanStepView)[]).filter((name) => JSON.stringify(step[name]) !== JSON.stringify(patch[name]));
  if (!changed.length) return step;
  const key = JSON.stringify(changed.map((name) => [name, patch[name]]));
  let held = patchedViews.get(step);
  if (held?.patch !== key) {
    patchedViews.set(step, held = { patch: key, view: { ...step, ...Object.fromEntries(changed.map((name) => [name, patch[name]])) } });
  }
  return held.view;
}

/** The view of `drawn` for `variant`; each step still pending from an earlier revision keeps its group from the files. */
export function drawnPlanView(drawn: DrawnPlan, variant: string | null, views = new PlanViews()): PlanView {
  const scope = variant ?? planVariants(drawn.plan)[0] ?? null;
  const earlier = (id: string) => drawn.pending.get(id)?.mark === 'earlier';
  const own = planDrawings(drawn.project, drawn.names, drawn.plan, scope, views, earlier);
  if (scope === null || !drawn.pending.size) return views.plan('', own);
  return views.plan('', own.map((drawing) => earlier(stepAddressId(scope, drawing.step.id))
    ? { ...drawing, step: patchedStep(drawing.step, { group: drawn.project.steps?.[drawing.step.id]?.group }) } : drawing));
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
  if (planned.steps === project.steps && held.size === Object.keys(authored).length && plan.steps.every(({ id }) => id in authored)) return plan;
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
