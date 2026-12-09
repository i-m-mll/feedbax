import { useEffect, useId, useMemo, useRef, useState, useSyncExternalStore, type ReactNode } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { newestRead } from '@/api/queryClient';
import { isRefusal } from '@/api/request';
import { shownError } from '@/api/shownErrors';
import { RegionSkeleton, StudioRegion, studioReadState } from '@/components/activity/StudioRegion';
import {
  catalogEntries, projectTrainFields, readStudioTrainAuthoring, useAuthoringCatalog,
} from '@/api/studioAuthoring';
import { studioBytes, studioName } from '@/components/activity/studioVocabulary';
import { declarationHelpId, helpAttributes, type HelpId } from '@/help/studioHelp';
import { labelOf } from './memberLabels';
import { CatalogPicker } from '@/components/ui/CatalogPicker';
import { FieldRow } from '@/components/ui/FieldRow';
import { MenuItem, MenuSubmenu } from '@/components/ui/Menu';
import { settingsFields } from '@/components/values/SettingsForm';
import { humanizeLabel } from '@/components/values/humanizeLabel';
import { FieldChange, ValueField } from '@/components/values/ValueField';
import { pointer } from '@/components/values/adapters/jsonSchema';
import { fromFieldView, type ProjectedEdit } from '@/components/values/adapters/fieldView';
import { rawField, rawText } from '@/components/values/adapters/raw';
import type { PlanStepView } from '@/features/pipeline/planView';
import { coversStep, selectedRuns, type PipelineSelection } from '@/features/pipeline/selection';
import type {
  AuthoredFileAddress, FieldResetEdit, JsonValue, StudioAuthoringField, StudioClassField, StudioSavedTrainKey, StudioTrainAuthoringRequest,
  TrainFieldRequest, TrainFieldView,
} from '@/generated/studioContracts';
import { UpdateRuleSchema } from '@/generated/studioContracts';
import type { ChangeMark, FieldCommit, FieldKindOffer, FieldModel } from '@/components/values/fieldModel';
import { reasonOf } from '@/components/values/fieldModel';
import { baseOf } from './documentPayload';
import type { ClassProjection } from '@/components/values/adapters/jsonSchema';
import { sameAuthoredFile, type AuthoredProject } from './authoredEdits';
import { ProjectEditConflictError, type ProjectEditController, type ProjectEditValidation } from './projectEditController';
import { stepRead } from './stepReads';
import { checkpointRuleText } from './evaluateAuthoring';
import { CheckpointEditor } from './StudioEvaluateAuthoring';
import { filesRemoval, sweepValueRuns, useRunRemoval } from './runRemoval';
import { sendWithStore, useAskStore } from './storeChoice';
import { editedElement } from '@/components/ui/ChoiceMenu';
import { inTrainingDocument, trainFieldDocument } from './trainingDocument';
import type { HeldRun } from './namedRun';

interface Props {
  readonly editor: ProjectEditController;
  readonly stepId: string;
  readonly selection?: PipelineSelection;
  readonly run?: StudioSavedTrainKey;
  /**
   * The plan of the saved revision is still to be read. With a `run` of the plan before it, or some of the step's runs
   * selected, the fields wait for it; otherwise they are the step's as its author wrote them.
   */
  readonly runPending?: boolean;
  /** Gives the run an edit of the whole of a step is made for, once the saved revision's plan is drawn. */
  readonly plannedRun?: (step: string) => Promise<StudioSavedTrainKey | undefined>;
  /** The saved revision's run of a drawn run's key, once that revision's step is known; none when it has no such run. */
  readonly heldRun?: HeldRun;
  readonly fieldRows?: readonly string[];
  /** The selected sweep values, when the selection is values: the rows are then stored by them where they are exactly their runs. */
  readonly fieldAxes?: Readonly<Record<string, readonly string[]>>;
  readonly step?: PlanStepView;
  readonly onChooseSweepValue?: (sweepId: string, valueId: string, extend: boolean) => void;
  /** The form is the Training view's: it shows the training document's fields. */
  readonly trainingDocument?: boolean;
  /** The training document's users an edit is made for, the step among them; without them, the step alone. */
  readonly chosen?: readonly string[];
  /** Takes the reason the service refuses to read the step's definition, which belongs on the step, and none once it reads. */
  readonly onRefused?: (reason: string | undefined) => void;
  /** The anchors of fields another editor draws with `StudioStepField`, which the form leaves out. */
  readonly omitted?: readonly string[];
  /** The reasons of the plan's Problems placed on the step's fields, by the anchor of the field each names. */
  readonly reasons?: ReadonlyMap<string, string>;
  /** The marks of the fields that fail only for want of a package, by the anchor of each field. */
  readonly marks?: ReadonlyMap<string, ReactNode>;
  /** Gathers the form's edits as changes of the run instead of writing them to the project. */
  readonly collect?: CollectedChanges;
}

/** A value the form gathered for the field at its anchor, and the text it was typed as. */
export interface CollectedValue {
  readonly value: JsonValue;
  readonly text: string;
}

/** The changes a form in collect mode gathers, by the anchor of the field each changes. */
export interface CollectedChanges {
  readonly values: ReadonlyMap<string, CollectedValue>;
  /** Gathers `value` for the field at `anchor`; without one, drops the field's change. */
  change(anchor: string, value?: CollectedValue): void;
}

/** A field's typed text as a value: read as JSON, else as text, as `feedbax run --set` reads it. */
export function typedValue(text: string): JsonValue {
  try {
    return JSON.parse(text) as JsonValue;
  } catch {
    return text;
  }
}

/** `model` and its parts showing the values `collect` gathered, each marked changed with a Reset that drops it. */
function collected(model: FieldModel, collect: CollectedChanges): FieldModel {
  const parts = model.parts?.map((part) => collected(part, collect));
  const kinds = model.kinds.map((offer) => ({ ...offer, enabled: offer.enabled && offer.kind === model.kind }));
  const shown = model.anchor === undefined ? undefined : collect.values.get(model.anchor);
  if (!shown) return { ...model, kinds, parts };
  const commit = model.commit;
  return {
    ...model, kinds, parts,
    ...model.value === undefined ? { text: shown.text } : { value: shown.value, text: shown.text },
    change: { from: { kind: 'value', text: model.text ?? rawText(model.value ?? null) }, reset: () => Promise.resolve(undefined) },
    commit: commit && ((edit) => {
      if (edit.kind !== 'reset') return commit(edit);
      collect.change(model.anchor!);
      return Promise.resolve(undefined);
    }),
  };
}

const settingsPrefix = '/settings';

/** The help of the fields the Service names outside a method's settings, by the pointer each edits. */
const checkpointsField = '/training_config/checkpoints';
const fieldHelp: Readonly<Record<string, HelpId>> = {
  '/method': 'trainingMethod',
  '/seed': 'seed',
  '/params/seed': 'seed',
  '/params/trial_set/count': 'sampleCount',
  '/checkpoint_initialization': 'checkpointCarryover',
  '/params/retention': declarationHelpId('feedbax.rollout', { section: 'params', name: 'retention' }),
  '/training_config/n_batches': 'batches',
  '/training_config/batch_size': 'batchSize',
  [checkpointsField]: 'checkpoints',
  '/training_config/replicates': 'trainReplicates',
};

function validateRecipe(
  authored: AuthoredProject, address: AuthoredFileAddress, documents: readonly string[],
): ProjectEditValidation {
  const bases: AuthoredFileAddress[] = [];
  let source = authored.steps?.[address.id]?.base;
  while (source && 'step' in source) {
    bases.push({ kind: 'step', id: source.step });
    source = authored.steps?.[source.step]?.base;
  }
  return (before, _after, direction) => {
    // Replaying an acknowledged gesture uses the saved revision. The writer can omit defaults from its optimistic form.
    if ((direction === 'edit' && !sameAuthoredFile(before, authored, address)) ||
        JSON.stringify(before.sweep) !== JSON.stringify(authored.sweep) ||
        documents.some((id) => JSON.stringify(before.documents?.[id]) !== JSON.stringify(authored.documents?.[id])) ||
        bases.some((base) => !sameAuthoredFile(before, authored, base))) {
      throw new ProjectEditConflictError();
    }
  };
}

type RunSelection = Pick<TrainFieldRequest, 'run' | 'rows' | 'axes' | 'chosen_steps'>;

/**
 * The runs an edit is made for: the named run, and the selected rows and sweep values when they are not the whole step
 * (rows that are every run of the step are the step, so that an edit there reaches runs the edit itself adds); and the
 * steps an edit of a document is made for, none being the step alone.
 */
function runSelection(
  run?: StudioSavedTrainKey, rows: readonly string[] = [], axes: Readonly<Record<string, readonly string[]>> = {},
  chosen: readonly string[] = [], step?: PlanStepView,
): RunSelection {
  if (!run) return {};
  if (step && new Set(rows).size === step.runs.length) rows = [];
  return {
    run, rows: [...rows],
    axes: rows.length ? Object.fromEntries(Object.entries(axes).map(([axis, values]) => [axis, [...values]])) : {},
    chosen_steps: [...chosen],
  };
}

/** The read of a step's definition for the runs `scope` names. */
const trainAuthoringQuery = (
  editor: ProjectEditController, projectId: string, stepId: string | undefined, revision: string, scope: RunSelection,
) => ({
  queryKey: ['train-authoring', projectId, stepId, revision, scope],
  ...stepRead(editor, revision, (signal) => readStudioTrainAuthoring(projectId, stepId!, { revision, ...scope }, signal)),
});

/** The read of a step's numeric fields for the runs `body` names. */
const trainFieldsQuery = (
  editor: ProjectEditController, projectId: string, stepId: string | undefined, body: TrainFieldRequest,
) => ({
  queryKey: ['train-fields', projectId, stepId, body],
  ...stepRead(editor, body.revision, (signal) => projectTrainFields(projectId, stepId!, body, signal)),
});

function useTrainFieldsQuery(
  editor: ProjectEditController, stepId: string | undefined, selection: RunSelection = {}, runPending = false,
) {
  const { project_id: projectId, revision } = useSyncExternalStore(editor.subscribe, editor.getSnapshot).saved;
  const body = { revision, ...selection };
  const queries = useQueryClient();
  return { body, fields: useQuery({
    ...trainFieldsQuery(editor, projectId, stepId, body),
    enabled: stepId !== undefined && !runPending,
    placeholderData: () => newestRead<Awaited<ReturnType<typeof projectTrainFields>>>(queries, ['train-fields', projectId, stepId]),
  }) };
}

/** A Train step's numeric fields' labels, by the dotted step-local path a sweep exception patches. */
export function useTrainFieldLabels(editor: ProjectEditController, stepId: string | undefined): ReadonlyMap<string, string> {
  const { data } = useTrainFieldsQuery(editor, stepId).fields;
  return useMemo(() => new Map((data?.fields ?? []).map(({ id, label }) => [jsonPointerPath(id), label])), [data]);
}

/** A Train step's class-valued fields as the server projects them for the whole step. */
export function useTrainClassFields(editor: ProjectEditController, stepId: string | undefined): readonly StudioClassField[] {
  const { project_id: projectId, revision } = useSyncExternalStore(editor.subscribe, editor.getSnapshot).saved;
  const { data } = useQuery({
    ...trainAuthoringQuery(editor, projectId, stepId, revision, {}),
    enabled: stepId !== undefined,
  });
  return data?.classes ?? [];
}

export function jsonPointerPath(id: string) {
  return id.split('/').slice(1).map((part) => part.replace(/~1/g, '/').replace(/~0/g, '~')).join('.');
}

/** The editors offered for an authored step, read before a plan says them. */
export function useStepEditors(editor: ProjectEditController, stepId: string | undefined) {
  const { project_id: projectId, revision } = useSyncExternalStore(editor.subscribe, editor.getSnapshot).saved;
  return useQuery({
    ...trainAuthoringQuery(editor, projectId, stepId, revision, {}),
    enabled: stepId !== undefined,
    select: ({ editors }) => editors ?? [],
  });
}

/** Makes an edit with the runs it is for, once they are known. */
type ForScope = (edit: (scope: RunSelection) => Promise<string | undefined>) => Promise<string | undefined>;

/** The step's numeric fields as the server projects them, and the edit that applies one through the run confirmation. */
function useTrainFields(
  editor: ProjectEditController, stepId: string, selection: RunSelection, forScope: ForScope, runPending = false,
) {
  const { outside } = useSyncExternalStore(editor.subscribe, editor.getSnapshot);
  const { fields } = useTrainFieldsQuery(editor, stepId, selection, runPending);
  const confirmRemoval = useRunRemoval();
  const askStore = useAskStore();
  function edit(field: string, change: ProjectedEdit | FieldResetEdit): Promise<string | undefined> {
    const from = document.activeElement;
    return forScope((scope) => editor.command(async (saved) => {
      const answer = await sendWithStore(askStore, () => editedElement(from, from), () => editor.flush(),
        (store_choice) => projectTrainFields(
          saved.project_id, stepId, { ...scope, revision: saved.revision, field, edit: change, store_choice }, editor.signal),
        (projected) => projected.store_choices);
      if (!answer) return undefined;
      const { problems = [], files = [], created = [], dependencies = [], removed_values: removedValues } = answer;
      if (problems[0]) return problems[0].reason;
      if ((files.length || created.length) && await confirmRemoval(sweepValueRuns(removedValues))) {
        const stored = editor.storeEdit(studioName('setField'), { files, created }, {
          reviewedRevision: saved.revision,
          dependencies: dependencies.map((id) => ({ kind: 'document', id })),
          validate: validateRecipe(saved.project, { kind: 'step', id: stepId }, dependencies),
        });
        await editor.flush();
        const settled = await stored;
        if (settled.status === 'refused') return shownError(settled.error);
      }
      return undefined;
    })).catch(shownError);
  }
  return { fields, edit: outside ? undefined : edit };
}

/** A field a sweep can start from, or a group of them as the Inspector's form groups them. */
export type SweepTarget =
  | { readonly kind: 'field'; readonly label: string; readonly help?: HelpId; readonly anchor: string }
  | { readonly kind: 'group'; readonly label: string; readonly help?: HelpId; readonly members: readonly SweepTarget[] };

/** The targets among `model` and its parts: a group with one target is that target. */
function sweepTargets(model: FieldModel): SweepTarget[] {
  if (model.parts?.length && model.type.kind !== 'vector' || model.type.kind === 'group' || model.type.kind === 'list') {
    const members = (model.parts ?? []).flatMap(sweepTargets);
    return members.length > 1 ? [{ kind: 'group', label: model.label, help: model.help, members }] : members;
  }
  const offered = model.kind !== 'sweep' && model.kinds.some(({ kind, enabled }) => kind === 'sweep' && enabled);
  return offered && model.anchor ? [{ kind: 'field', label: model.label, help: model.help, anchor: model.anchor }] : [];
}

export function SweepTargetItem({ target, onChoose }: { target: SweepTarget; onChoose(anchor: string): void }) {
  return target.kind === 'field'
    ? <MenuItem onClick={() => onChoose(target.anchor)}><span {...helpAttributes(target.help)}>{target.label}</span></MenuItem>
    : <MenuSubmenu label={target.label} help={target.help}>
      {target.members.map((member) => <SweepTargetItem key={member.label} target={member} onChoose={onChoose} />)}
    </MenuSubmenu>;
}

/**
 * The step's fields a sweep can start from, as items of the menu at the end of its card's shape line, nested as the
 * Inspector's form nests them. Choosing one goes to the field; the sweep is made by the text it commits.
 */
export function SweepFieldItems({ editor, stepId, onChoose }: {
  editor: ProjectEditController; stepId: string; onChoose(anchor: string): void;
}) {
  const form = useTrainForm({ editor, stepId });
  return <>{form.fields.flatMap(sweepTargets).map((target) =>
    <SweepTargetItem key={target.label} target={target} onChoose={onChoose} />)}</>;
}

/** A list of numbers as typed, bracketed or not; any other text is a sequence rule's, which the service reads. */
export function sequenceValue(text: string): JsonValue {
  const trimmed = text.trim();
  const items = trimmed.replace(/^\[(.*)\]$/s, '$1').split(',').map((item) => item.trim());
  const numbers = items.map(Number);
  return items.every((item, index) => item && Number.isFinite(numbers[index])) ? numbers : trimmed;
}

const sequenceText = (value: JsonValue) => Array.isArray(value) ? `[${value.join(', ')}]` : rawText(value);

/**
 * A field of the step's definition, drawn by its control: a choice, a list of choices, a sequence typed as a list or a
 * rule, or read-only.
 */
function authoringField(field: StudioAuthoringField, commit?: (value: JsonValue) => Promise<string | undefined>, changed?: ChangeMark): FieldModel {
  const { control } = field;
  const change = control ? commit : undefined;
  const model = rawField({
    id: field.id, label: field.label, help: fieldHelp[field.id], value: field.value, changed,
    type: control?.kind === 'choice' || control?.kind === 'choices' ? { kind: control.kind, options: control.options.map(
      ({ value, label, size_bytes }) => ({ value, label, detail: size_bytes == null ? undefined : studioBytes(size_bytes) }),
    ) }
      : control?.kind === 'sequence' ? { kind: 'string' } : { kind: 'readOnly' },
    change: control?.kind === 'sequence' && change ? (text) => change(sequenceValue(String(text))) : change,
  });
  const rule = control ? undefined : UpdateRuleSchema.safeParse(field.value);
  return { ...model, text: rule?.success ? checkpointRuleText(rule.data) : sequenceText(field.value), anchor: field.id };
}

/**
 * A Train or Evaluate step's form for the runs `props` selects: its definition, and its fields in the order and
 * nesting the Inspector draws them, each with its anchor. The Add Sweep menu reads the same fields for the whole step.
 */
function useTrainForm(props: Props) {
  const { editor, stepId, onChooseSweepValue } = props;
  const selection = props.selection ?? { kind: 'steps', stepIds: [stepId] };
  const { saved, outside } = useSyncExternalStore(editor.subscribe, editor.getSnapshot);
  /** The changed mark of the field at `id`, a pointer in the definition: the base of the document it is read from. */
  const changeMark = (id: string, reset?: () => Promise<string | undefined>): ChangeMark | undefined => {
    const base = baseOf(saved.project.documents, trainFieldDocument(saved.project.steps?.[stepId], id));
    return base === undefined ? undefined : { from: { kind: 'base', name: labelOf(saved.project.documents, base) }, reset };
  };
  const { project_id: projectId, revision } = saved;
  const methodLabel = useId();
  const methodChangeId = useId();
  const [methodReason, setMethodReason] = useState<string>();
  const scope = runSelection(props.run, props.fieldRows, props.fieldAxes, props.chosen, props.step);
  const runsChosen = !!props.step && !coversStep(props.step, selection) && selectedRuns(props.step, selection).length > 0;
  /** A run of an earlier plan, or one last seen, says which values to show, and only the next plan says what it has become. */
  const waits = !!props.runPending && (!!props.run || runsChosen);
  /** The fields are drawn before the plan that says which run they are read from. */
  const unplanned = !!props.runPending && !waits && !!props.plannedRun;
  /** Makes an edit now, for the runs shown, or before the plan, for the whole step once the plan is drawn. */
  const forScope: ForScope = (edit) => {
    if (props.collect) return Promise.resolve(undefined);
    if (unplanned) return props.plannedRun!(stepId).then((run) => edit(runSelection(run)));
    // An edit on a drawn run the saved revision has yet to name waits for it, and is made on that revision's run.
    const { run: drawn, heldRun, fieldRows, fieldAxes, chosen, step } = props;
    if (!waits || !drawn || !heldRun) return edit(scope);
    return heldRun(drawn).then((run) => run && edit(runSelection(run, fieldRows, fieldAxes, chosen, step)));
  };
  const shows = (id: string) => !props.trainingDocument || inTrainingDocument(id);
  const queries = useQueryClient();
  const definition = useQuery({
    ...trainAuthoringQuery(editor, projectId, stepId, revision, scope),
    enabled: !waits,
    placeholderData: () => newestRead<Awaited<ReturnType<typeof readStudioTrainAuthoring>>>(queries, ['train-authoring', projectId, stepId]),
  });
  const catalog = useAuthoringCatalog();
  const confirmRemoval = useRunRemoval();
  const askStore = useAskStore();
  const numeric = useTrainFields(editor, stepId, scope, forScope, waits);
  const active = useRef<AbortController | null>(null);
  const shown = definition.data;
  const refused = [definition.error, numeric.fields.error].find(isRefusal);
  const refusal = refused && shownError(refused);
  const onRefused = useRef(props.onRefused);
  onRefused.current = props.onRefused;
  useEffect(() => { onRefused.current?.(refusal); }, [refusal]);
  useEffect(() => () => onRefused.current?.(undefined), []);

  useEffect(() => {
    const lifetime = new AbortController();
    active.current = lifetime;
    return () => lifetime.abort();
  }, [editor, stepId]);

  /** Makes one change or class sweep edit for the selected runs, confirming the runs it removes; in collect mode, gathers a change. */
  function apply(change: Pick<StudioTrainAuthoringRequest, 'change' | 'class_sweep' | 'reset'>, label: string): Promise<string | undefined> {
    if (props.collect) {
      if (change.change) props.collect.change(change.change.field, { value: change.change.value, text: rawText(change.change.value) });
      return Promise.resolve(undefined);
    }
    const lifetime = active.current;
    if (!lifetime) return Promise.resolve(undefined);
    const from = document.activeElement;
    return forScope((scope) => editor.command(async (saved) => {
      // An edit that waited for the plan is made though its form has closed.
      if (lifetime.signal.aborted && !unplanned) return undefined;
      const { revision } = saved;
      const recipe = await sendWithStore(askStore, () => editedElement(from, from), () => editor.flush(),
        (store_choice) => readStudioTrainAuthoring(saved.project_id, stepId, { revision, ...scope, ...change, store_choice }, editor.signal),
        (answer) => answer.store_choices);
      if (!recipe) return undefined;
      if (!recipe.files.length && !recipe.created?.length ||
          !await confirmRemoval(sweepValueRuns(recipe.removed_values))) return undefined;
      const latest = editor.getSnapshot();
      if (latest.saved.revision !== revision || latest.pending || latest.outside) throw new ProjectEditConflictError();
      const stored = editor.storeEdit(label, recipe, {
        reviewedRevision: revision,
        dependencies: recipe.documents.map((id) => ({ kind: 'document', id })),
        validate: validateRecipe(latest.saved.project, { kind: 'step', id: stepId }, recipe.documents),
      });
      await editor.flush();
      const settled = await stored;
      if (settled.status === 'refused') return shownError(settled.error);
      return undefined;
    })).catch(shownError);
  }

  const projected = numeric.fields.data?.fields ?? [];
  const members = (sweepId?: string) => new Set(props.step && sweepId && selection.kind !== 'steps'
    ? selectedRuns(props.step, selection).map((row) => row.values[sweepId]).filter(Boolean) : []);
  const collect = props.collect;
  /** A projected field's edit: written for the selected runs, or in collect mode, its typed text gathered. */
  const numericEdit = collect ? (id: string, edit: ProjectedEdit) => {
    if (edit.kind === 'text') collect.change(id, { value: typedValue(edit.text), text: edit.text });
    return Promise.resolve(undefined);
  } : numeric.edit;
  const fieldModel = (field: TrainFieldView): FieldModel => ({ ...fromFieldView(field, numeric.fields.data!, {
    id: JSON.stringify([projectId, stepId, props.fieldRows, field.id]),
    commit: numericEdit && ((edit) => numericEdit(field.id, edit)),
    changed: field.changed ? changeMark(field.id, !collect && numeric.edit ? () => numeric.edit!(field.id, { kind: 'reset' }) : undefined) : undefined,
    rowSelection: !!props.fieldRows?.length,
    selectedMembers: members(field.sweep?.id),
    chooseMember: field.sweep && onChooseSweepValue
      ? (valueId, extend) => onChooseSweepValue(field.sweep!.id, valueId, extend) : undefined,
  }), help: fieldHelp[field.id], anchor: field.id });
  const definedFields = shown?.fields ?? [];
  const savedMethod = definedFields.find(({ id }) => id === '/method');
  const chosenMethod = savedMethod && collect?.values.get(savedMethod.id);
  /** The method field, showing a method collect mode gathered; the settings stay those of the saved method. */
  const methodField = savedMethod && chosenMethod ? { ...savedMethod, value: chosenMethod.value } : savedMethod;
  const methods = catalogEntries(catalog.data, 'training_methods');
  const method = catalog.data?.registries.training_methods.entries
    .find((entry) => 'key' in entry && entry.key === savedMethod?.value);
  const settingsSchema = method && 'settings_schema' in method ? method.settings_schema : undefined;
  // The settings form draws the fields below `/settings` by the method's schema.
  const choices = definedFields.filter(({ id, control }) =>
    id !== '/method' && id !== settingsPrefix && !id.startsWith(settingsPrefix + '/') && control?.kind !== 'number' && shows(id));
  const sequences = new Map(definedFields.filter(({ control }) => control?.kind === 'sequence').map((field) => [field.id, field]));
  const steps = projected.filter(({ id }) => !id.startsWith(settingsPrefix + '/') && shows(id));
  const byPath = new Map(projected.map((field) => [field.id, field]));
  const editable = !!shown && !outside;
  const mixed = shown?.mixed ?? [];
  /** The selected runs hold different values at this pointer, or at an object holding it. */
  const isMixed = (at: string) => mixed.some((differs) => at === differs || at.startsWith(differs + '/'));
  const classFields = new Map((shown?.classes ?? []).map((field) => [field.id, field]));
  /** The changed mark of the value at `id`, a pointer in the definition, when a difference of its document sets it. */
  const changedAt = (id: string): ChangeMark | undefined => shown?.changed?.includes(id)
    ? changeMark(id, editable && !collect ? () => apply({ reset: id }, studioName('reset')) : undefined) : undefined;
  const methodChange = changedAt('/method');
  const rowSelection = !!scope.rows?.length;
  /** A class field's kind, members and edits. Its sweep is changed only with the whole step selected. */
  function classProjection(field: StudioClassField): ClassProjection {
    const { sweep } = field;
    const kind = sweep ? 'sweep' : 'value';
    const keeps = sweep ? field.selected_value ?? sweep.members[0]?.id : undefined;
    const picked = members(sweep?.id);
    const kinds: FieldKindOffer[] = (['value', 'sweep'] as const).map((offer) => ({
      kind: offer,
      enabled: editable && !(rowSelection && offer !== kind || offer === 'sweep' && !sweep && !field.can_sweep ||
        offer === 'value' && !!sweep && !keeps),
    }));
    const commit: FieldCommit | undefined = editable && !(sweep && rowSelection) ? (edit) => {
      switch (edit.kind) {
        case 'set': return apply({ change: { field: field.id, value: edit.value } }, field.label);
        case 'to_sweep': return apply({ class_sweep: { field: field.id, edit: { kind: 'to_sweep' } } }, field.label);
        case 'to_value': return !edit.value_id ? Promise.resolve(undefined) : apply({ class_sweep: { field: field.id, edit: { kind: 'to_value', value_id: edit.value_id } } }, field.label);
        case 'add_member': case 'remove_member': return apply({ class_sweep: { field: field.id, edit } }, field.label);
        default: return Promise.resolve(undefined);
      }
    } : undefined;
    return { classes: field.classes, field: {
      kind, kinds, keeps, commit,
      members: sweep ? {
        values: sweep.members.map(({ id, label, value }) => ({ id, text: label, option: value, selected: picked.has(id) })),
        choose: onChooseSweepValue && ((id, extend) => onChooseSweepValue(sweep.id, id, extend)),
      } : undefined,
    } };
  }

  /** `model` with the reason of the plan's Problem placed on it. */
  const placed = (model: FieldModel): FieldModel => ({ ...model, reason: model.reason ?? props.reasons?.get(model.anchor!) });
  const written: FieldModel[] = [
    ...choices.map((field) => placed(authoringField(field,
      editable ? (value) => apply({ change: { field: field.id, value } }, field.label) : undefined, changedAt(field.id)))),
    ...steps.map((field) => placed(fieldModel(field))),
    ...settingsSchema && shown?.settings ? settingsFields({
      schema: settingsSchema, declaration: typeof savedMethod?.value === 'string' ? savedMethod.value : undefined, value: shown.settings,
      anchor: (path) => settingsPrefix + pointer(path),
      mixed: (path) => isMixed(settingsPrefix + pointer(path)),
      reason: (path) => props.reasons?.get(settingsPrefix + pointer(path)),
      changed: (path) => changedAt(settingsPrefix + pointer(path)),
      projected: (path) => {
        const at = settingsPrefix + pointer(path);
        const field = byPath.get(at);
        if (field) return fieldModel(field);
        const sequence = sequences.get(at);
        if (!sequence) return undefined;
        const model = authoringField(sequence,
          editable ? (value) => apply({ change: { field: at, value } }, sequence.label) : undefined, changedAt(at));
        return isMixed(at) ? { ...model, value: undefined, text: null } : model;
      },
      write: editable ? (path, value) => apply({ change: { field: settingsPrefix + pointer(path), value } }, humanizeLabel(path.at(-1) ?? '')) : undefined,
      choose: editable ? (path, key) => apply({ change: { field: settingsPrefix + pointer(path), value: key } }, humanizeLabel(path.at(-1) ?? '')) : undefined,
      classed: (path) => {
        const field = classFields.get(settingsPrefix + pointer(path));
        return field && classProjection(field);
      },
    }) : [],
  ];
  const fields = collect ? written.map((model) => collected(model, collect)) : written;
  /** Writes `value` in the field at `anchor`, for the fields the form draws with an editor of their own. */
  const write = editable ? (model: FieldModel, value: JsonValue) => apply({ change: { field: model.anchor!, value } }, model.label) : undefined;
  return {
    shown, refusal, editable, methodField, methods, methodChange, methodReason, setMethodReason, methodLabel, methodChangeId,
    isMixed, apply, fields, definition, numeric, catalog, write,
  };
}

type FieldWrite = (model: FieldModel, value: JsonValue) => Promise<string | undefined>;

/** A Train's checkpoint rule, edited as its clauses; a value that is no rule is drawn as it is, with its Problem. */
function TrainCheckpointRule({ model, write }: { model: FieldModel; write?: FieldWrite }) {
  const [refusal, setRefusal] = useState<string>();
  const rule = UpdateRuleSchema.safeParse(model.value);
  if (!rule.success) return <ValueField model={model} />;
  return <div data-field={model.anchor} className="contents">
    <CheckpointEditor key={JSON.stringify(rule.data)} initial={rule.data} kinds={['clauses']} name={model.label} help={model.help}
      disabled={!write} problem={refusal ?? model.reason}
      onSave={(next) => { void write?.(model, next as JsonValue).then(setRefusal); }} />
  </div>;
}

/** `model` drawn by its own editor where it has one. */
function TrainField({ model, write }: { model: FieldModel; write?: FieldWrite }) {
  return model.anchor === checkpointsField ? <TrainCheckpointRule model={model} write={write} /> : <ValueField model={model} />;
}

export function StudioTrainAuthoringForm(props: Props) {
  const { editor, stepId } = props;
  const {
    shown, refusal, editable, methodField, methods, methodChange, methodReason, setMethodReason, methodLabel, methodChangeId,
    isMixed, apply, fields, definition, numeric, catalog, write,
  } = useTrainForm(props);
  if (refusal !== undefined) return null;
  return (
    <StudioRegion state={studioReadState('definition', shown && numeric.fields.data,
      definition.error ?? numeric.fields.error ?? catalog.error, () => {
        void definition.refetch();
        void numeric.fields.refetch();
        void catalog.refetch();
      })}>
      <section aria-label={studioName('definition')} className="grid gap-1">
        {methodField && <div data-field={methodField.id} className="contents"><FieldRow label={methodField.label} help={fieldHelp[methodField.id]} labelId={methodLabel}
          below={(methodReason ?? props.reasons?.get('/method')) && <p role="alert">{methodReason ?? props.reasons?.get('/method')}</p>}>
          <CatalogPicker aria-labelledby={methodLabel} aria-describedby={methodChange ? methodChangeId : undefined} className="w-full" entries={methods}
            trailing={<>{props.marks?.get('/method')}{methodChange && <FieldChange change={methodChange} id={methodChangeId}
              onReset={() => { void methodChange!.reset!().then((refusal) => setMethodReason(reasonOf(refusal))); }} />}</>}
            value={typeof methodField.value === 'string' && !isMixed('/method') ? methodField.value : null}
            placeholder={isMixed('/method') ? studioName('mixed') : undefined}
            disabled={!editable || !methodField.control}
            onChoose={(key) => { void apply({ change: { field: '/method', value: key } }, methodField.label).then(setMethodReason); }} />
        </FieldRow></div>}
        {fields.filter(({ anchor }) => !anchor || !props.omitted?.includes(anchor))
          .map((model) => <TrainField key={model.id} model={model} write={write} />)}
      </section>
    </StudioRegion>
  );
}

/** One field of the step's form, at `anchor`, drawn inside another editor under its own `label`. */
export function StudioStepField({ anchor, label, help, ...props }: Props & { anchor: string; label: string; help?: HelpId }) {
  const { fields, shown, definition, numeric, write } = useTrainForm({ ...props, onRefused: undefined });
  const model = fields.find((field) => field.anchor === anchor);
  if (model) return <TrainField model={{ ...model, label, help }} write={write} />;
  // The form says why a read failed.
  return shown && numeric.fields.data || definition.error || numeric.fields.error ? null
    : <StudioRegion state={{ kind: 'loading' }} skeleton={<RegionSkeleton className="h-control" />} />;
}
