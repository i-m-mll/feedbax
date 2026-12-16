import type { PipelineMapStepSource } from '@/components/pipeline/StudioPipelineMap';
import type { ShownPlan } from './shownPlan';
import { studioFormat, studioName, studioReason } from '@/components/activity/studioVocabulary';
import type { PlanRunView, PlanView } from '@/features/pipeline/planView';
import {
  BatchCheckpointSchema, StepReferenceSchema, UnresolvedValueSchema, UpdateRuleSchema, stepKinds,
  type BatchCheckpoint, type CheckpointRule, type JsonValue, type ProjectValueEdit, type Step, type StepReference,
  type StoredCheckpointRule, type StudioTrialName,
  type SubsetTerms, type UnresolvedValue, type UpdateCadence, type UpdateCheckpoint, type UpdateRule,
} from '@/generated/studioContracts';
import { modelSourceSubset } from './createCheckpointTrain';
import { ProjectEditConflictError, type ProjectEditController } from './projectEditController';
import { planRows, savedRunId } from './planShares';
import { stepAddressId } from './planSteps';
import { savedRunKey } from './projectWindowPlan';
import { documentSubjects, stepSelections } from './authoredInputs';
import { inputAxisEdits } from './selectionEdits';

const rollout = 'feedbax.rollout';
export const checkpointLabel = (update: number) => studioFormat('checkpointAtUpdate', { update });

/** A rule's clauses as shown: its single updates together, then each cadence. */
export function checkpointRuleText(rule: UpdateRule): string {
  const updates = rule.flatMap((clause) => 'at' in clause ? [clause.at] : []);
  const cadences = rule.flatMap((clause) => 'every' in clause ? [clause] : []);
  return [
    ...updates.length ? [studioFormat('checkpointUpdates', { updates: updates.join(', ') })] : [],
    ...cadences.map(({ every: count, from, through }) =>
      from != null && through != null ? studioFormat('checkpointCadenceSpan', { count, from, through })
        : from != null ? studioFormat('checkpointCadenceFrom', { count, from })
          : through != null ? studioFormat('checkpointCadenceThrough', { count, through })
            : studioFormat('checkpointCadence', { count })),
  ].join(' · ');
}

/** A checkpoint rule the Evaluate inspector edits, or the text of one written that does not say a rule. */
export type EditableCheckpointRule = 'last' | BatchCheckpoint | UpdateRule | UnresolvedValue;

export function editableCheckpointRule(rule: StoredCheckpointRule | CheckpointRule | null | undefined): EditableCheckpointRule | undefined {
  if (rule === 'last') return rule;
  if (typeof rule === 'string') return { kind: 'unresolved', text: rule };
  const point = BatchCheckpointSchema.safeParse(rule);
  if (point.success) return point.data;
  const series = UpdateRuleSchema.safeParse(rule);
  if (series.success) return series.data;
  const held = UnresolvedValueSchema.safeParse(rule);
  return held.success ? held.data : undefined;
}

/** A rule as a step stores it: a draft that says no rule is stored as its exact text. */
export function storedCheckpointRule(rule: EditableCheckpointRule): StoredCheckpointRule {
  return typeof rule === 'object' && !Array.isArray(rule) && 'text' in rule ? rule.text : rule;
}

const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);

/** A checkpoint rule and the selections of a subject that hold it, by index. */
export interface SelectionCheckpoint {
  readonly rule: EditableCheckpointRule;
  readonly selections: readonly number[];
}

/**
 * The checkpoint rules of a subject's selections as Studio edits them: one rule for every selection when they share
 * it, else one per selection. A selection whose rule Studio does not edit leaves none.
 */
export function selectionCheckpoints(selections: readonly StepReference[]): SelectionCheckpoint[] | undefined {
  const rules = selections.map(({ checkpoint }) => editableCheckpointRule(checkpoint));
  if (!rules.length || rules.some((rule) => rule === undefined)) return undefined;
  const [first] = rules as EditableCheckpointRule[];
  return rules.every((rule) => same(rule, first))
    ? [{ rule: first, selections: selections.map((_, index) => index) }]
    : (rules as EditableCheckpointRule[]).map((rule, index) => ({ rule, selections: [index] }));
}

/** An update of a step's run that bounds the checkpoints a rule can read. */
export interface CheckpointBound {
  readonly step: string;
  readonly update: number;
}

/**
 * The updates every run a checkpoint rule reads has: from the largest origin (a fresh run's starting state, update 0,
 * or past a continuation's origin), and up to the fewest batches. Each end names the step whose run sets it.
 */
export interface CheckpointRange {
  readonly after: CheckpointBound;
  readonly through: CheckpointBound;
}

/**
 * The kinds of checkpoint rule the inspector edits: the last update, one update, a list, one cadence, or several
 * clauses (a list and any number of cadences).
 */
export type CheckpointKind = 'last' | 'at' | 'list' | 'every' | 'clauses';

/** One cadence as typed: every this many updates, optionally from and through an update. */
export interface CadenceDraft {
  readonly every: number | null;
  readonly from: number | null;
  readonly through: number | null;
}

/** A checkpoint rule as its editor holds it: the kind chosen and the numbers typed for it, valid or not. */
export type CheckpointDraft =
  | { kind: 'last' }
  | { kind: 'at'; at: number | null }
  | { kind: 'list'; updates: string }
  | { kind: 'every' } & CadenceDraft
  | { kind: 'clauses'; updates: string; cadences: readonly CadenceDraft[] };

export type CadenceField = 'every' | 'from' | 'through';

/** The draft field a reason belongs on; a field of the clauses' cadences by its index. */
export type CheckpointDraftField = 'at' | 'updates' | CadenceField | `${CadenceField}.${number}`;

const cadenceDraft = ({ every, from, through }: { every: number; from?: number | null; through?: number | null }): CadenceDraft =>
  ({ every, from: from ?? null, through: through ?? null });

/** `rule` as its editor holds it, as the first of `kinds` that states it, or as clauses. */
export function checkpointDraft(rule: EditableCheckpointRule, kinds?: readonly CheckpointKind[]): CheckpointDraft {
  const offers = (kind: CheckpointKind) => !kinds || kinds.includes(kind);
  if (rule === 'last') return { kind: 'last' };
  if ('text' in rule) return { kind: 'list', updates: rule.text };
  if (!Array.isArray(rule)) return { kind: 'at', at: rule.at };
  const updates = rule.flatMap((clause) => 'at' in clause ? [clause.at] : []).join(', ');
  const cadences = rule.flatMap((clause) => 'every' in clause ? [cadenceDraft(clause)] : []);
  if (!updates && cadences.length === 1 && offers('every')) return { kind: 'every', ...cadences[0] };
  if (!cadences.length && offers('list')) return { kind: 'list', updates };
  return { kind: 'clauses', updates, cadences };
}

/** An empty draft of `kind`, holding nothing until its fields are filled. */
export function emptyCheckpointDraft(kind: CheckpointKind): CheckpointDraft {
  switch (kind) {
    case 'last': return { kind };
    case 'at': return { kind, at: null };
    case 'list': return { kind, updates: '' };
    case 'every': return { kind, every: null, from: null, through: null };
    case 'clauses': return { kind, updates: '', cadences: [] };
  }
}

/** Why a checkpoint draft is wrong, on the field that is. */
export interface CheckpointDraftProblem {
  readonly field: CheckpointDraftField;
  readonly reason: string;
}

/**
 * What a draft saves and why it is wrong. A list that says no rule saves its text; a rule outside `range` saves with
 * its reason. A draft with a required field empty, or a number no rule takes, saves nothing.
 */
export function checkpointDraftRule(draft: CheckpointDraft, range?: CheckpointRange):
  { readonly rule?: EditableCheckpointRule; readonly problem?: CheckpointDraftProblem } {
  const first = range && (range.after.update ? range.after.update + 1 : 0);
  /** The end of `range` that `update` lies beyond, if any. */
  const beyond = (update: number) => !range ? undefined
    : update < first! ? range.after : update > range.through.update ? range.through : undefined;
  const outside = (field: CheckpointDraftField, bound: CheckpointBound | undefined) => bound && range && {
    field, reason: studioFormat('checkpointRange', { step: bound.step, from: first!, through: range.through.update }),
  };
  switch (draft.kind) {
    case 'last': return { rule: 'last' };
    case 'at': {
      if (draft.at === null) return {};
      const parsed = BatchCheckpointSchema.safeParse({ at: draft.at });
      if (!parsed.success) return { problem: { field: 'at', reason: studioReason('wholeUpdate', String(draft.at)) } };
      return { rule: parsed.data, problem: outside('at', beyond(parsed.data.at)) };
    }
    case 'list': {
      const text = draft.updates.trim();
      if (!text) return {};
      if (text === 'last') return { rule: 'last' };
      const listed = listedUpdates(text);
      if ('problem' in listed) return { rule: { kind: 'unresolved', text }, problem: listed.problem };
      return { rule: listed.clauses, problem: outside('updates', listed.clauses.map(({ at }) => beyond(at)).find((end) => end !== undefined)) };
    }
    case 'every': {
      const made = cadenceClause(draft, (field) => field);
      return 'clause' in made ? { rule: [made.clause] } : made;
    }
    case 'clauses': {
      const text = draft.updates.trim();
      const listed = text ? listedUpdates(text) : { clauses: [] };
      if ('problem' in listed) return { problem: listed.problem };
      const cadences: UpdateCadence[] = [];
      for (const [index, cadence] of draft.cadences.entries()) {
        if (cadence.every === null && cadence.from === null && cadence.through === null) continue;
        const made = cadenceClause(cadence, (field) => `${field}.${index}`);
        if (!('clause' in made)) return made;
        cadences.push(made.clause);
      }
      const rule = [...listed.clauses, ...cadences];
      if (!rule.length) return {};
      return { rule, problem: outside('updates', listed.clauses.map(({ at }) => beyond(at)).find((end) => end !== undefined)) };
    }
  }
}

/** The single updates of a list typed as `10, 50`, or why it is no list of distinct updates. */
function listedUpdates(text: string): { readonly clauses: UpdateCheckpoint[] } | { readonly problem: CheckpointDraftProblem } {
  if (!/^\d+(?:\s*,\s*\d+)*$/.test(text)) {
    return { problem: { field: 'updates', reason: studioReason('invalidCheckpointRule', text) } };
  }
  const updates = text.split(',').map(Number);
  const parsed = UpdateRuleSchema.safeParse(updates.map((at) => ({ at })));
  if (!parsed.success || new Set(updates).size !== updates.length) {
    return { problem: { field: 'updates', reason: studioReason('invalidUpdateList', text) } };
  }
  return { clauses: updates.map((at) => ({ at })) };
}

/** The cadence `draft` states, nothing while its interval is empty, or why it states none; `field` names its fields. */
function cadenceClause(draft: CadenceDraft, field: (name: CadenceField) => CheckpointDraftField):
  { readonly clause: UpdateCadence } | { readonly problem: CheckpointDraftProblem } | Record<string, never> {
  if (draft.every === null) return {};
  for (const name of ['every', 'from', 'through'] as const) {
    const value = draft[name];
    if (value !== null && !(Number.isSafeInteger(value) && (value > 0 || value === 0 && name !== 'every'))) {
      return { problem: { field: field(name), reason: studioReason('positiveUpdates', String(value)) } };
    }
  }
  if (draft.from !== null && draft.through !== null && draft.from > draft.through) {
    return { problem: { field: field('through'), reason: studioReason('reversedUpdates', `${draft.from}–${draft.through}`) } };
  }
  return { clause: {
    every: draft.every,
    ...(draft.from !== null && { from: draft.from }),
    ...(draft.through !== null && { through: draft.through }),
  } };
}

export type TrialSet =
  | { kind: 'every_condition' }
  | { kind: 'conditions'; ids: string[] }
  | { kind: 'sample'; count: number };

export type TrialDomain =
  /** The trials the Task states, once they are read. */
  | { kind: 'fixed'; conditions: StudioTrialName[] | undefined }
  | { kind: 'sampler' };

export type StoppedEvaluationSubject = {
  runId: string;
  jobId: string;
  at: number;
};

export function exactCheckpoint(step: Step | undefined): number | undefined {
  const subject = StepReferenceSchema.safeParse(step?.inputs?.subject);
  if (!subject.success) return undefined;
  const checkpoint = subject.data.checkpoint;
  return checkpoint && typeof checkpoint === 'object' && !Array.isArray(checkpoint) && 'at' in checkpoint
    ? checkpoint.at : undefined;
}

/**
 * Whether every one of `members`, runs of one step, has trials its Task states, or every one samples them, as the
 * Service plans their rows; none while one is unresolved or they differ.
 */
export function managedTrialKind(projection: ShownPlan | undefined, members: readonly PlanRunView[]): TrialDomain['kind'] | undefined {
  if (!projection || !members.length) return undefined;
  const { variant, step } = savedRunKey(members[0].id);
  const rows = planRows(projection, stepAddressId(variant, step));
  const kinds = new Set(members.map(({ id }) => {
    const count = rows?.get(id)?.evaluation_conditions;
    return count == null ? undefined : count ? 'fixed' as const : 'sampler' as const;
  }));
  return kinds.size === 1 ? [...kinds][0] : undefined;
}

/** The trials an authored rule names by itself, unnamed, which are what is offered while the subject's Task is unknown. */
export function authoredTrialDomain(rule: TrialSet): TrialDomain {
  return rule.kind === 'sample' ? { kind: 'sampler' }
    : { kind: 'fixed', conditions: rule.kind === 'conditions' ? rule.ids.map((id) => ({ id, name: null })) : [] };
}

export function validTrialSet(rule: TrialSet, domain: TrialDomain | undefined): boolean {
  if (rule.kind === 'sample') {
    return domain?.kind === 'sampler' && Number.isInteger(rule.count) && rule.count >= 1 && rule.count <= 10_000;
  }
  if (domain?.kind !== 'fixed') return false;
  if (rule.kind === 'every_condition') return true;
  const known = new Set(domain.conditions?.map(({ id }) => id));
  return rule.ids.length > 0 && rule.ids.every((id) => known.has(id));
}

/** A selection of an Evaluate subject that Studio edits: its reference, its restriction, and where that is written. */
export interface EvaluationSubject {
  readonly reference: StepReference;
  /** The selection's own terms; a named subset has none to edit. */
  readonly terms?: SubsetTerms;
  /** The pointer of the selection's `where`. */
  readonly where: string;
}

/** The selections of an Evaluate step's subject, each with the pointer of its `where`. */
export function evaluationSubjects(step: Step): EvaluationSubject[] {
  const listed = Array.isArray(step.inputs?.subject);
  return (stepSelections(step.inputs?.subject) ?? []).map((reference, index) => {
    const where = reference.where ?? {};
    return { reference, terms: 'subset' in where ? undefined : where,
      where: listed ? `/inputs/subject/${index}/where` : '/inputs/subject/where' };
  });
}

/** The trial-set rule an inline Evaluate step's base states. */
export function authoredTrialSet(step: Step): TrialSet | undefined {
  const params = 'inline' in step.base ? (step.base.inline as { params?: { trial_set?: TrialSet } }).params : undefined;
  return params?.trial_set;
}

export async function createEvaluation(
  editor: ProjectEditController, source: PipelineMapStepSource, plan: PlanView, projection: ShownPlan,
  stopped?: StoppedEvaluationSubject,
) {
  const { saved } = editor.getSnapshot();
  if (saved.revision !== projection.revision || stopped && saved.project.sweep) throw new ProjectEditConflictError();
  const { step, members, where } = modelSourceSubset(source, plan, projection, 'produces_model');
  const checkpoint = stepKinds[step.kind].checkpoints && { checkpoint: stopped ? { at: stopped.at } : 'last' as const };
  if (stopped && (
    members.length !== 1 || members[0].id !== stopped.runId ||
    !projection.rows.find(({ key }) => savedRunId(key) === stopped.runId)?.attempts?.some(
      ({ job_id, status }) => job_id === stopped.jobId && status === 'stopped',
    )
  )) throw new ProjectEditConflictError();
  const kind = managedTrialKind(projection, members);
  if (!kind) throw new Error('Choose managed runs that share a trial-set rule.');
  const trialSet: TrialSet = kind === 'fixed' ? { kind: 'every_condition' } : { kind: 'sample', count: 1 };
  const { id, label } = await editor.nameMember({ kind: 'step', step: 'evaluate' }, projection.revision);
  await editor.createFiles(studioName('newStep'), [{
    kind: 'step', id,
    step: {
      kind: 'evaluate', label,
      base: { inline: {
        evaluation_type: rollout,
        params: { trial_set: trialSet, seed: 0 },
      } },
      inputs: { subject: { step: step.id, ...checkpoint, ...(where && { where }) } },
      sweep: { axes: { subject: { input: 'subject' } } },
    },
  }], projection.revision);
  return id;
}

/** How a document subject reads its document: as an initial Model, or as a Loaded Model with its weights. */
export type SubjectDocumentKind = 'initial_model' | 'loaded_model';

/** A document an Evaluate step evaluates, on the Task and Objective it declares. */
export interface DocumentSubject {
  readonly kind: 'document';
  readonly reads: SubjectDocumentKind;
  readonly document: string;
  readonly task?: string;
  readonly objective?: string;
}

/** What an Evaluate step's subject reads: an initial Model or Loaded Model document, or checkpoints of Train steps. */
export type AuthoredSubject = DocumentSubject | { kind: 'steps'; selections: StepReference[] };

/** The subject an edit points an Evaluate step at: a document, or one Train step's checkpoint or Synthesize step's model. */
export type EvaluateSubject = DocumentSubject | { kind: 'step'; step: string; reads: 'checkpoint' | 'model' };

/** What an Evaluate step's subject reads; of listed documents, the first, on the Task and Objective they share. */
export function evaluateSubject(step: Step): AuthoredSubject | undefined {
  const inputs = step.inputs ?? {};
  const subject = inputs.subject;
  const source = (binding: unknown, kind: string) => {
    const parsed = binding as { kind?: string; source?: { document?: unknown } } | null | undefined;
    return parsed?.kind === kind && typeof parsed.source?.document === 'string' ? parsed.source.document : undefined;
  };
  const [first] = documentSubjects(subject) ?? [];
  if (first) {
    return {
      kind: 'document', reads: first.kind, document: first.source.document, task: source(inputs.task, 'task'),
      objective: statedObjective(step),
    };
  }
  const selections = stepSelections(subject);
  return selections ? { kind: 'steps', selections } : undefined;
}

const documentReference = (kind: SubjectDocumentKind | 'task' | 'objective', document: string) =>
  ({ kind, source: { document } }) as const;

/** The Objective document an Evaluate or Analyze step states, whatever its subject. */
export function statedObjective(step: Step): string | undefined {
  const binding = step.inputs?.objective as { kind?: string; source?: { document?: unknown } } | null | undefined;
  return binding?.kind === 'objective' && typeof binding.source?.document === 'string' ? binding.source.document : undefined;
}

/** The edits that make a step state Objective `document`, or state none and read its Model's producer's. */
export function objectiveEdits(step: Step, document: string | undefined): ProjectValueEdit[] {
  const present = 'objective' in (step.inputs ?? {});
  if (document === undefined) return present ? [{ op: 'remove', path: '/inputs/objective' }] : [];
  if (statedObjective(step) === document) return [];
  return [{ op: present ? 'replace' : 'add', path: '/inputs/objective', value: documentReference('objective', document) }];
}

/**
 * The edits that point an Evaluate step's subject at `next`. A step subject reads its Task and Objective from the
 * step that made its model and fans out over the subject's members; a document subject declares its Task and Objective and has
 * no subject or checkpoint axis.
 */
export function evaluateSubjectEdits(step: Step, next: EvaluateSubject): ProjectValueEdit[] {
  const current = evaluateSubject(step);
  const inputs = step.inputs ?? {};
  const set = (path: string, present: boolean, value: JsonValue): ProjectValueEdit =>
    ({ op: present ? 'replace' : 'add', path, value });
  if (next.kind === 'step') {
    const read = (checkpoint: StoredCheckpointRule | null | undefined): JsonValue =>
      next.reads === 'checkpoint' ? { step: next.step, checkpoint: checkpoint ?? 'last' } : { step: next.step };
    if (current?.kind === 'steps') {
      const [first] = current.selections;
      if (current.selections.length === 1 && first.step === next.step) return [];
      return [set('/inputs/subject', true, read(current.selections.find(({ checkpoint }) => checkpoint != null)?.checkpoint))];
    }
    return [
      set('/inputs/subject', 'subject' in inputs, read(undefined)),
      ...Object.keys(inputs).filter((role) => role === 'task' || role === 'objective').reverse()
        .map((role) => ({ op: 'remove', path: `/inputs/${role}` }) as const),
      ...inputAxisEdits(step, 'subject'),
    ];
  }
  const edits: ProjectValueEdit[] = [];
  if (current?.kind === 'document') {
    if (current.reads !== next.reads) edits.push(set('/inputs/subject', true, documentReference(next.reads, next.document)));
    else if (current.document !== next.document) edits.push(set('/inputs/subject/source/document', true, next.document));
  } else {
    edits.push(set('/inputs/subject', 'subject' in inputs, documentReference(next.reads, next.document)));
    const axes = Object.entries(step.sweep?.axes ?? {});
    const kept = axes.filter(([, axis]) => !axis || !('input' in axis && axis.input === 'subject') && !('checkpoint_rule' in axis));
    const { axes: _axes, ...rest } = step.sweep ?? {};
    if (!kept.length && !Object.values(rest).some((value) => value != null && Object.keys(value).length)) {
      if (step.sweep) edits.push({ op: 'remove', path: '/sweep' });
    } else if (kept.length !== axes.length) {
      edits.push(set('/sweep/axes', true, Object.fromEntries(kept) as JsonValue));
    }
  }
  for (const role of ['task', 'objective'] as const) {
    const document = next[role];
    if (document !== undefined && (current?.kind !== 'document' || current[role] !== document)) {
      edits.push(set(`/inputs/${role}`, role in inputs, documentReference(role, document)));
    }
  }
  return edits;
}
