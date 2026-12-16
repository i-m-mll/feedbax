import { BarChart3, FileText, FlaskConical, PlayCircle, Wand2 } from 'lucide-react';
import type { ResultStatus, SeenRun } from '@/components/ui/StatusMark';
import type {
  ValueType,
  CodeDifference, EnvironmentDifference, RegistryBinding, StudioActivityJob, StudioEvaluateValueSource, VersionNotice,
  StudioDefinitionChange, StudioPlanReviewSource, StudioEvaluationResultDetail,
  StudioSavedTrainChange, ValidityReason, RunPodAccountProblem, GuardViolation, JobFailure, Place, Refusal, RefusalSlot, RefusalText,
} from '@/generated/studioContracts';
import { refusalTexts } from '@/generated/studioContracts';
import { humanizeLabel } from '@/components/values/humanizeLabel';
import type { ValueKind } from '@/components/values/fieldModel';
import vocabulary from './vocabulary.json';

export type StudioNameId = keyof typeof vocabulary.name;
export type StudioReasonId = keyof typeof vocabulary.reason;
export type StudioRunStatusId = StudioActivityJob['status'];
/** A run's status with its result's validity folded in: what one mark draws. */
export type StudioResultState = ResultStatus;

const runStatus = vocabulary.status.run satisfies Record<StudioResultState, string>;
const stepGlyphs = {
  flask: FlaskConical,
  wand: Wand2,
  play: PlayCircle,
  chart: BarChart3,
  page: FileText,
};

export function studioName(id: StudioNameId) {
  return vocabulary.name[id];
}

export function studioAccessibleName(id: StudioNameId, value?: string | number) {
  return value === undefined || value === '' ? studioName(id) : `${studioName(id)} ${value}`;
}

/** A name with why what it names does not apply. */
export function studioReasonedName(id: StudioNameId, reason: string) {
  return studioFormat('reasonedName', { name: studioName(id), reason });
}

export function studioUnit(id: keyof typeof vocabulary.unit) {
  return vocabulary.unit[id];
}

export function studioFieldLabel(id: StudioNameId, label: string) {
  return studioFormat('fieldLabel', { label, name: studioName(id).toLowerCase() });
}

/** The accessible name of a chosen class's only parameter, drawn in its field's box under the field's label. */
export function studioParameterLabel(field: string, parameter: string) {
  return studioFormat('fieldLabel', { label: field, name: parameter });
}

export function studioFieldKindLabel(label: string, kind: ValueKind) {
  return studioFormat('fieldKind', { label, name: studioName('kind').toLowerCase(), value: studioName(kind) });
}

export function studioReplayLabel(update: number) {
  return studioFormat('replayUpdate', { name: studioName('replay'), update });
}

/** One interval of a plotted metric: its element, its updates, sample count and range, and its step when chained. */
export function studioMetricSample({ metric, element, start, end, count, min, max, step }: {
  metric: string; element?: number; start: number; end: number; count: number; min: string; max: string;
  step?: { label: string; start: number; end: number };
}) {
  return [
    element !== undefined && `${metric}[${element}]`,
    studioFormat('metricInterval', { start, end, count, min, max }),
    step && studioFormat('metricStepSample', { step: step.label, start: step.start, end: step.end }),
  ].filter(Boolean).join(' · ');
}

/** Where a value an Evaluate step reads comes from, with the label of the step that trains or changes it. */
export interface EvaluateOrigin {
  readonly kind: StudioEvaluateValueSource['kind'];
  readonly step: string;
}

export function evaluateOrigin(source: StudioEvaluateValueSource): EvaluateOrigin {
  return { kind: source.kind, step: source.name };
}

export function studioEvaluateValueSource(origin: EvaluateOrigin) {
  return studioFormat(origin.kind === 'trained' ? 'trainedValue' : 'evaluateChangedValue', { step: origin.step });
}

/** Where a value comes from, by the names the source carries. An exception reads by the runs it picks (`runs`, as the Exceptions list reads them). */
export function studioPlanValueSource(source: StudioPlanReviewSource, runs?: string) {
  switch (source.kind) {
    case 'exception':
      return runs ? studioFormat('fieldSource', { kind: studioName('exception'), name: runs }) : studioName('exception');
    case 'sweep_value': {
      if (!source.axis_name) throw new Error(`Sweep value source ${source.key} names no axis.`);
      const name = source.member_count == null ? source.name
        : `${source.name} ${studioFormat('memberCount', { count: source.member_count })}`;
      return studioFormat('fieldSource', { kind: source.axis_name, name });
    }
    case 'upstream':
      return studioFormat('trainedValue', { step: source.name });
    case 'step':
      return studioFormat('fieldSource', { kind: studioName('step'), name: source.name });
    case 'document':
      return studioFormat('fieldSource', { kind: studioName('document'), name: source.name });
    case 'variant':
      return studioFormat('fieldSource', { kind: studioName('variant'), name: source.name });
  }
}

const countFormat = new Intl.NumberFormat();
const usdFormat = new Intl.NumberFormat(undefined, { style: 'currency', currency: 'USD', maximumFractionDigits: 6 });
const dateTimeFormat = new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeStyle: 'long' });

const byteUnits = ['B', 'kB', 'MB', 'GB', 'TB'] as const;
const byteCount = new Intl.NumberFormat(undefined, { maximumSignificantDigits: 3 });

export function studioBytes(count: number) {
  let scale = 0;
  while (scale < byteUnits.length - 1 && Number(count.toPrecision(3)) >= 1000 ** (scale + 1)) scale += 1;
  return `${byteCount.format(count / 1000 ** scale)} ${byteUnits[scale]}`;
}

const wholeCount = new Intl.NumberFormat(undefined, { maximumFractionDigits: 0 });
const tenthCount = new Intl.NumberFormat(undefined, { maximumFractionDigits: 1 });

/** A length of time: tenths of a second under ten seconds, whole seconds under a minute, then its two largest units. */
export function studioDuration(seconds: number) {
  const unit = (count: number, id: 'second' | 'minute' | 'hour') => `${wholeCount.format(count)} ${studioUnit(id)}`;
  if (seconds < 10) return `${tenthCount.format(seconds)} ${studioUnit('second')}`;
  const whole = Math.round(seconds);
  if (whole < 60) return unit(whole, 'second');
  const [large, small, units] = whole < 3600
    ? [Math.floor(whole / 60), whole % 60, ['minute', 'second'] as const]
    : [Math.floor(whole / 3600), Math.floor(whole % 3600 / 60), ['hour', 'minute'] as const];
  return small ? `${unit(large, units[0])} ${unit(small, units[1])}` : unit(large, units[0]);
}

export function studioMoney(microusd: number) {
  return usdFormat.format(microusd / 1_000_000);
}

export function studioDateTime(epochMs: number) {
  return dateTimeFormat.format(epochMs);
}

/**
 * A format whose `{name}` slots are filled with nodes, such as a link to the object a value names,
 * rather than with text.
 */
export function studioFormatParts<T>(id: keyof typeof vocabulary.format, values: Readonly<Record<string, T>>): (string | T)[] {
  return vocabulary.format[id].split(/(\{[A-Za-z]+\})/).flatMap((part): (string | T)[] => {
    const key = /^\{([A-Za-z]+)\}$/.exec(part)?.[1];
    if (key === undefined) return part ? [part] : [];
    if (!(key in values)) throw new Error(`Missing Studio format value ${key} for ${id}`);
    return [values[key]];
  });
}

/** `template` with each `{slot}` replaced by what `value` gives for its name. */
function fillTemplate(template: string, value: (slot: string) => string) {
  return template.replace(/\{([A-Za-z]+)\}/g, (_, slot: string) => value(slot));
}

export function studioFormat(
  id: keyof typeof vocabulary.format,
  values: Readonly<Record<string, string | number>> = {},
) {
  return fillTemplate(vocabulary.format[id], (key) => {
    const value = values[key];
    if (value === undefined) throw new Error(`Missing Studio format value ${key} for ${id}`);
    return String(value);
  });
}

/** How a caller draws what a refusal names that Studio shows by a label: a place or a run, or a key. */
export type RefusalLabel = (named: Place | string) => string;

function refusalValue(slot: RefusalSlot, value: unknown, label: RefusalLabel): string {
  if (Array.isArray(value)) return value.map((item) => refusalValue(slot, item, label)).join(', ');
  switch (slot) {
    case 'authored': return `“${String(value)}”`;
    case 'place': case 'run': return label(value as Place);
    case 'key': return label(String(value));
    case 'literal': return humanizeLabel(String(value));
    case 'number': case 'name': case 'server': return String(value);
    case 'bytes': return studioBytes(value as number);
    case 'record': throw new Error('A refusal text names no record');
  }
}

/** A refusal's text from its declaration, each place, run and key drawn by `label`. */
export function formatRefusal(text: RefusalText, refusal: Readonly<Record<string, unknown>>, label: RefusalLabel) {
  return fillTemplate(text.template, (slot) => {
    const kind = text.slots[slot];
    if (kind === undefined || !(slot in refusal)) throw new Error(`Missing refusal value ${slot}`);
    return refusalValue(kind, refusal[slot], label);
  });
}

/** What a refusal says, in Studio's words, each place, run and key it names drawn by `label`. */
export function refusalText(refusal: Refusal, label: RefusalLabel) {
  return formatRefusal(refusalTexts[refusal.code], refusal, label);
}

export function studioCountOf(count: number, total: number) {
  return studioFormat('ofCount', { count: countFormat.format(count), total: countFormat.format(total) });
}

export function studioRunStatus(status: StudioResultState) {
  return runStatus[status];
}

/** A status a run was last seen with, as its mark's tooltip says it. */
export function studioLastSeen({ status, at }: SeenRun) {
  return studioFormat('lastSeen', { status: studioRunStatus(status), date: studioDateTime(at) });
}

export function studioValidity(id: keyof typeof vocabulary.status.validity) {
  return vocabulary.status.validity[id];
}

function binding({ family, key, version }: RegistryBinding) {
  return `${family} ${key} ${version}`;
}

function environmentChange({ distribution, before, after }: EnvironmentDifference) {
  return `${distribution} ${before} → ${after ?? studioValidity('removed')}`;
}

/** A reason as the inspector draws it: its title, then one row per change. */
export interface StudioValidityRows {
  readonly title: string;
  readonly changes: readonly string[];
}

/**
 * One piece of evidence that a result is out of date. The wire omits defaulted `kind` fields, so reasons
 * are told apart by their required fields.
 */
export function studioValidityReason(reason: ValidityReason): StudioValidityRows {
  if ('member' in reason) {
    return {
      title: studioValidity('input'),
      changes: [`${reason.role} ${reason.member} ${studioValidity(!reason.after ? 'removed' : reason.before ? 'changed' : 'added')}`,
        ...(reason.detail ? [reason.detail] : [])],
    };
  }
  if ('path' in reason) {
    return { title: studioValidity('file'), changes: [`${reason.path.path} ${studioValidity(reason.status ?? 'changed')}`] };
  }
  return { title: studioValidity('output'), changes: [studioValidity('earlierForm')] };
}

function codeChange(difference: CodeDifference) {
  return 'path' in difference
    ? [difference.path.path, studioValidity(difference.status), ...(difference.functions ?? [])].join(' ')
    : `${binding(difference.before)} → ${difference.after ? binding(difference.after) : studioValidity('removed')}`;
}

/** What made a result that differs from the present code and environment, which leaves the result current. */
export function studioVersionNotice(notice: VersionNotice): StudioValidityRows[] {
  const code = [...notice.code ?? [], ...notice.outside_computation ?? []];
  return [
    ...notice.traced === false ? [{ title: studioValidity('code'), changes: [studioValidity('unverifiable')] }] : [],
    ...code.length ? [{ title: studioValidity('source'), changes: code.map(codeChange) }] : [],
    ...notice.environment?.length
      ? [{ title: studioValidity('environment'), changes: notice.environment.map(environmentChange) }] : [],
  ];
}

export function studioMachineStatus(status: keyof typeof vocabulary.status.machine) {
  return vocabulary.status.machine[status];
}

export function studioStock(stock: keyof typeof vocabulary.status.stock) {
  return vocabulary.status.stock[stock];
}

/** A RunPod account's Problem, or `none` for an account that is not connected. */
export function studioRunPodProblem(problem: RunPodAccountProblem | 'none') {
  if (problem === 'none') return vocabulary.status.runpodProblem.none;
  if (problem.problem === 'refused') {
    return studioFormat('runpodRefused', { route: vocabulary.status.runpodRoute[problem.route ?? 'account'] });
  }
  return vocabulary.status.runpodProblem[problem.problem];
}

export function studioMachinePower(state: keyof typeof vocabulary.status.power) {
  return vocabulary.status.power[state];
}

export function studioOpeningStep(step: keyof typeof vocabulary.status.openingStep) {
  return vocabulary.status.openingStep[step];
}

export function studioOpeningStage(step: keyof typeof vocabulary.status.openingStage) {
  return vocabulary.status.openingStage[step];
}

export function studioDefinitionStatus(status: keyof typeof vocabulary.status.definition) {
  return vocabulary.status.definition[status];
}

export function studioEvaluationPlacement(placement: NonNullable<StudioEvaluationResultDetail['placement']>) {
  return vocabulary.status.evaluationPlacement[placement];
}

export function studioCheckpointStatus(status: keyof typeof vocabulary.status.checkpoint) {
  return vocabulary.status.checkpoint[status];
}

export function studioRunPhase(phase: string | null | undefined) {
  return phase && Object.prototype.hasOwnProperty.call(vocabulary.status.phase, phase)
    ? vocabulary.status.phase[phase as keyof typeof vocabulary.status.phase]
    : null;
}

export function studioReason(id: StudioReasonId, value: string) {
  return vocabulary.reason[id].replace('{value}', () => value);
}

/** The place in a step's definition that a reason or problem names. */
export type StudioPlace = NonNullable<Place['part']>;

/** The name of a place, as its link draws it. */
export function studioPlaceName(place: StudioPlace | null) {
  switch (place?.part) {
    case 'model': return studioName('model');
    case 'task': return place.start ? place.start.name : place.initializes ? studioName('initializes')
      : place.parameter ? humanizeLabel(place.parameter) : studioName('task');
    case 'objective': return studioName('objective');
    case 'training': return place.setting ? humanizeLabel(place.setting) : studioName('training');
    case 'method': return place.setting ? humanizeLabel(place.setting.split('.').at(-1)!) : studioName('trainingMethod');
    case 'analysis': return place.name;
    case 'input': return humanizeLabel(place.role);
    case 'set': return studioName(place.entry ? 'entry' : 'set');
    case 'step': return place.field ? humanizeLabel(place.field) : studioName('step');
    case undefined: return studioName('step');
  }
}

/** A changed value, as a stale run's reason draws it. */
export function studioChange(before: unknown, after: unknown) {
  return `${JSON.stringify(before)} → ${JSON.stringify(after)}`;
}

/** A typed reason as one line of text: the name of what it is about, then what it says. */
export function studioMentionReason(name: string, detail: string) {
  return `${name} · ${detail}`;
}

/** Whether a place is a document as a whole, rather than a field or member of it that Studio names. */
export function studioPlaceIsDocument(place: StudioPlace | null): boolean {
  return place?.part === 'model' || place?.part === 'objective' ||
    place?.part === 'task' && !place.parameter && !place.initializes && !place.start;
}

/**
 * The name of what a problem is about: its place when that names a field, else the deepest field of its document it
 * points into, labelled as Studio labels a field. A pointer's index or encoded entry key is not a field.
 */
export function studioProblemName({ at: { part = null, document_pointer } = {} }: Refusal) {
  const field = studioPlaceIsDocument(part)
    ? document_pointer?.split('/').slice(1).filter((name) => /^[A-Za-z_]\w*$/.test(name)).at(-1) : undefined;
  return field ? humanizeLabel(field) : studioPlaceName(part);
}

/** A place a row's Problem names, by Studio's name for its part; a row's Problem names no key. */
function problemLabel(named: Place | string) {
  if (typeof named === 'string') throw new Error('A Problem names a key only through its caller');
  return studioPlaceName(named.part ?? null);
}

/** What a problem says, in Studio's words where the plan states it by code. */
export function studioProblemDetail(problem: Refusal) {
  if (problem.code === 'models_differ') return studioReason('modelsDiffer', studioName('subject'));
  if (problem.code === 'unknown_row' && problem.missing_subject) return studioReason('noBaseRow', problem.missing_subject);
  return refusalText(problem, problemLabel);
}

/** The unavailable package a problem is about, when it is one. */
export function problemPackage(problem: Refusal): string | undefined {
  return 'package' in problem ? problem.package : undefined;
}

/** A problem as one line of text: the name of what it is about, then what it says. */
export function studioProblemReason(problem: Refusal) {
  return studioMentionReason(studioProblemName(problem), studioProblemDetail(problem));
}

/** What a definition change says: the values it changed, or the field it changed when it carries none. */
export function studioChangeDetail(change: StudioDefinitionChange | StudioSavedTrainChange) {
  return 'before' in change ? studioChange(change.before, change.after) : studioValidity('changed');
}

const guardValue = new Intl.NumberFormat(undefined, { maximumSignificantDigits: 6 });

/** What a guard a Train run did not meet says: each metric it read, its value, the update, and the guard. */
export function studioGuardReason({ values, update, holds }: GuardViolation) {
  return studioFormat('guardViolated', {
    label: values.map(({ label }) => label).join(', '),
    value: values.map(({ value }) => typeof value === 'number' ? guardValue.format(value) : value).join(', '),
    update: String(update), holds,
  });
}

/** Why a run failed: its refusal in Studio's words, its guard, or the ref of the defect it failed on. A run's failure
 * names a place only by its step. */
export function studioRunFailure(failure: JobFailure) {
  if ('defect' in failure) return studioReason('runDefect', failure.defect);
  if (failure.code === 'guard_violated') return studioGuardReason(failure.guard);
  return refusalText(failure, (named) => typeof named === 'string' ? '' : named.step ?? '');
}

/** The guard a run failed on, if it failed on one. */
export function runGuard(failure: JobFailure | null | undefined) {
  return failure && 'code' in failure && failure.code === 'guard_violated' ? failure.guard : null;
}

/** A run's reason as one line of text, for its status tooltip. */
export function studioRunReason({ openingReason, problems = [], change, reason }: {
  readonly openingReason?: string;
  readonly problems?: readonly Refusal[];
  readonly change?: StudioDefinitionChange | StudioSavedTrainChange;
  readonly reason?: string;
}) {
  if (openingReason) return openingReason;
  if (problems.length) return problems.map(studioProblemReason).join('\n');
  if (change) return studioMentionReason(studioPlaceName(change.place), studioChangeDetail(change));
  return reason;
}

export function studioStep(kind: keyof typeof vocabulary.step | StudioActivityJob['kind']) {
  const step = kind === 'render' ? 'analyze' : kind;
  const { glyph } = vocabulary.step[step];
  return {
    Icon: stepGlyphs[glyph as keyof typeof stepGlyphs],
    tint: `var(--studio-kind-${step})`,
    name: studioName(kind === 'render' ? 'figures' : kind),
  };
}

/** A type as its base, shape, unit dimensions and space, with its name when present. */
export function studioValueType({ base, shape = [], dimensions = {}, space }: ValueType, name?: string) {
  const unit = Object.entries(dimensions).filter(([, exponent]) => exponent).map(([name, exponent]) =>
    exponent === 1 ? name : `${name}^${exponent}`).join('·');
  return [name, studioName(base), shape.length ? shape.join('×') : undefined, unit || undefined, space].filter(Boolean).join(' · ');
}
