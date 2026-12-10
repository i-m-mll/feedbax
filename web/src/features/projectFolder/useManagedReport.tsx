import { useId, useState, type FormEvent } from 'react';
import { UnreadStatusWord } from '@/components/activity/StudioRunStatus';
import type { ShownPlan } from './shownPlan';
import { documentPayload, stepDocument } from './documentPayload';
import { studioFormat, studioName, studioRunStatus } from '@/components/activity/studioVocabulary';
import { ChangeRow, ProblemRow } from '@/features/projectWindow/StudioProblems';
import { Button } from '@/components/ui/Button';
import { Dialog } from '@/components/ui/Dialog';
import { Select } from '@/components/ui/Select';
import { TextArea, TextField } from '@/components/ui/TextField';
import { bindStudioCommand, commandAttributes, type StudioCommand, type StudioCommandId } from '@/features/projectWindow/studioCommands';
import { outputName, type PlanView } from '@/features/pipeline/planView';
import {
  ProjectValueEditSchema, ReportDocumentSchema, StepReferenceSchema, reportDocumentSchemaId, type ReportDocument, type StudioProjectFilePatch,
  type StepReference, type StudioSavedTrainKey,
} from '@/generated/studioContracts';
import {
  isReportViewSource, reportViewBlock, reportViewKind, reportViewRole, type ReportViewKind, type ReportViewSource,
} from './createManagedStep';
import type { ProjectEditController, ProjectEditSnapshot } from './projectEditController';
import { labelOf, nameIn, variantNames, type VariantNames } from './memberLabels';
import { elementLabel } from './analysisElements';
import { savedRunId, stepSourceRows } from './projectWindowPlan';
import { SavedReportResult } from './SavedLightProducts';
import type { GestureFailures } from './refusals';
import { StudioName, studioLabel } from '@/help/StudioName';

type Block = ReportDocument['blocks'][number];
type ViewBlock = Exclude<Block, { markdown: string }>;
type BlockAction = Extract<StudioCommandId, 'moveEarlier' | 'moveLater' | 'remove'>;

/**
 * A view a Report can take, named as the plan's revision labels its variant, `names`: its step (unless `withStep` is
 * false), its own label, and its run when the step has several.
 */
export function viewName(names: VariantNames, plan: PlanView, { key, name }: ReportViewSource, withStep = true) {
  const named = variantNames(names, key.variant);
  const step = plan.steps.find(({ id }) => id === key.step);
  if (!step) throw new Error(`The plan has no step ${key.step}.`);
  const run = step.runs.length > 1 ? step.runs.find(({ id }) => id === savedRunId(key)) : undefined;
  if (step.runs.length > 1 && !run) throw new Error(`The plan has no run ${savedRunId(key)}.`);
  return outputName(...withStep ? [nameIn(named.steps, key.step)] : [], nameIn(named.elements[key.step], name),
    ...run ? [run.label] : []);
}

function viewAddress({ key, name, view }: ReportViewSource) {
  return JSON.stringify([key.variant, key.step, key.row, name, view.product]);
}

/** The role a figure or table block places. */
const blockRole = (block: Block) => 'figure' in block ? block.figure : 'table' in block ? block.table : undefined;

/** A view pin's IDs, independent of the displayed value labels. */
function viewPin(where: StepReference['where']) {
  if (where && ('subset' in where || where.rule || where.bound_ranks)) return undefined;
  return (where?.clauses ?? []).map((clause) => Object.entries(clause).sort(([left], [right]) => left.localeCompare(right))
    .map(([axis, values]) => [axis, values.map(({ id }) => id).sort()]));
}

/** A view pin's text, equal for equal pins; none for a binding chosen otherwise than by a pin. */
function pinText(where: StepReference['where']) {
  const pin = viewPin(where);
  return pin?.length ? JSON.stringify(pin) : undefined;
}

/** The block without its repeat. */
function once(block: ViewBlock): ViewBlock {
  const { repeat: _, ...rest } = block;
  return rest;
}

/** The binding without a pin Studio wrote; a hand-written rule or a named subset stays. */
function unpinned(binding: StepReference): StepReference {
  const { where, ...rest } = binding;
  if (!where || 'subset' in where || !where.clauses) return binding;
  const { clauses: _, ...kept } = where;
  return Object.keys(kept).length ? { ...rest, where: kept } : rest;
}

const eachPrefix = 'each:';

/** Where a refusal lands: a field, a block by index, or the open dialog. */
type Place = 'title' | 'completeness' | `block:${number}` | 'dialog';

/** The report document a Report step holds, as the draft has it. */
export function stepReport({ draft, saved }: Pick<ProjectEditSnapshot, 'draft' | 'saved'>, stepId: string | undefined) {
  const step = stepId ? draft.steps?.[stepId] : undefined;
  const base = step?.kind === 'report' ? step.base : undefined;
  const document = stepDocument(base);
  const authored = document ? draft.documents?.[document] : undefined;
  const parsed = authored?.schema === reportDocumentSchemaId
    ? ReportDocumentSchema.safeParse(documentPayload(draft.documents, saved.composed, document!)) : undefined;
  const values = document ? saved.report_values[document] : undefined;
  if (parsed?.success && !values) throw new Error(`The Report ${document} has no values`);
  return { step, document, report: parsed?.success ? parsed.data : undefined, values };
}

export function useManagedReport({
  editor, snapshot, plan, names, projection, variant, stepId, run, wholeStep, focused, failures,
}: {
  editor: ProjectEditController;
  /** Where the step's refused gestures land. */
  failures: GestureFailures;
  snapshot: ProjectEditSnapshot;
  plan: PlanView;
  /** The labels the shown plan's revision gives the members of each variant. */
  names: VariantNames;
  projection?: ShownPlan;
  variant: string | null;
  stepId?: string;
  run?: StudioSavedTrainKey;
  wholeStep: boolean;
  focused: boolean;
}) {
  const { draft, outside, pending, saved } = snapshot;
  const { step, document, report, values } = stepReport(snapshot, stepId);
  const planned = run && projection?.window_map?.rows.find(({ key }) => savedRunId(key) === savedRunId(run));
  const retained = planned?.light?.result ?? planned?.light?.previous;
  const previewUrl = retained?.products.report;
  const scope = JSON.stringify([saved.project_id, variant, stepId, document]);
  const [dialog, setDialog] = useState<{ scope: string; revision: string; kind: 'text' | ReportViewKind }>();
  const [viewChoice, setViewChoice] = useState<string | null>(null);
  const [selection, setSelection] = useState<{ scope: string; index: number }>();
  /** A refused gesture's reason, on the field, block or open dialog it was made in. */
  const [refusal, setRefusal] = useState<{ scope: string; at: Place; reason: string }>();
  const fieldId = useId();
  const shared = document && (plan.steps.some(({ id, documentUses }) => id !== stepId && documentUses?.includes(document))
    || Object.entries(draft.steps ?? {}).some(([id, { base }]) => id !== stepId && 'document' in base && base.document === document));
  const direct = !step?.sweep && !step?.deltas?.length;
  /** Whether its commands apply; a gesture made while the workspace is unsettled waits for it. */
  const applies = !!report && !!document && wholeStep && direct && !outside && !shared;
  const editable = applies && !pending;
  const views = projection?.window_map?.analysis_elements?.filter(isReportViewSource)
    .filter(({ key }) => key.variant === variant) ?? [];
  const viewsOf = (kind: ReportViewKind) => views.filter((source) => reportViewKind(source) === kind);
  const inputs = step?.inputs ?? {};
  const opened = dialog?.scope === scope && dialog.revision === saved.revision && focused ? dialog.kind : undefined;
  const selected = selection?.scope === scope ? selection.index : undefined;
  /** A view input's source; an unresolved one names no member, and reads by its spelling. */
  const referenceName = (step: string, element: string, unresolved?: true | null) => unresolved ? outputName(step, element)
    : outputName(labelOf(draft.steps, step), elementLabel(draft, saved.composed, step, element));

  /** The runs a view block can draw: each run of its source view, and each axis a rule can name on the source step. */
  function runChoices(block: Block) {
    const role = blockRole(block);
    const parsed = role !== undefined ? StepReferenceSchema.safeParse(inputs[role]) : undefined;
    if (!parsed?.success || 'markdown' in block) return undefined;
    const reference = parsed.data;
    const sources = views.filter(({ view }) => view.step === reference.step && view.element === reference.element &&
      view.product === reference.product);
    if (sources.length < 2 && !block.repeat) return undefined;
    const axes = projection && variant ? stepSourceRows(projection, reference.step, variant).axes : [];
    const pinned = pinText(reference.where);
    const chosen = block.repeat ? eachPrefix + block.repeat.axis
      : sources.find(({ view }) => pinned !== undefined && pinText(view.where) === pinned);
    return {
      role: role!, reference, sources,
      value: typeof chosen === 'string' ? chosen : chosen ? viewAddress(chosen) : null,
      items: [
        ...sources.map((source) => ({ value: viewAddress(source), label: viewName(names, plan, source) })),
        ...axes.map(({ id, name }) => ({ value: eachPrefix + id, label: studioFormat('eachAxis', { axis: name }) })),
      ],
    };
  }

  /** Draws the role of block `index` from the run `value` names, or once per value of the axis it names. */
  function chooseRuns(index: number, value: string) {
    const block = report?.blocks[index];
    const choices = block && runChoices(block);
    if (!report || !choices || value === choices.value) return;
    const { role, reference, sources } = choices;
    const axis = value.startsWith(eachPrefix) ? value.slice(eachPrefix.length) : undefined;
    const source = axis === undefined ? sources.find((item) => viewAddress(item) === value) : undefined;
    if (axis === undefined && !source) return;
    const blocks = report.blocks.map((item) => 'markdown' in item || blockRole(item) !== role ? item
      : axis === undefined ? once(item) : { ...item, repeat: { ...item.repeat, axis } });
    setBlocks(studioName('editBlockRuns'), `block:${index}`, blocks, {
      ...inputs, [role]: axis === undefined ? source!.view : unpinned(reference),
    });
  }

  function chooseLayout(index: number, layout: 'stacked' | 'side_by_side') {
    const block = report?.blocks[index];
    if (!block || 'markdown' in block || !block.repeat || (block.repeat.layout ?? 'stacked') === layout) return;
    const path = `/payload/blocks/${index}/repeat/layout`;
    save(studioName('editRepeatLayout'), `block:${index}`, [layout === 'stacked' ? { op: 'remove', path }
      : { op: block.repeat.layout === undefined ? 'add' : 'replace', path, value: layout }]);
  }

  const runsField = (index: number) => `${fieldId}-runs-${index}`;
  const layoutField = (index: number) => `${fieldId}-layout-${index}`;
  function fieldCommand(id: 'editBlockRuns' | 'editRepeatLayout', index: number) {
    const block = report?.blocks[index];
    const shown = !!block && (id === 'editBlockRuns' ? !!runChoices(block) : 'repeat' in block && !!block.repeat);
    return bindStudioCommand(id, () => {
      globalThis.document.getElementById(id === 'editBlockRuns' ? runsField(index) : layoutField(index))?.focus();
    }, { enabled: applies && shown, subject: block ? String(index + 1) : undefined });
  }

  /** The step's problems about block `index`, or about no block when `index` is undefined. */
  const blockProblems = (index?: number) => (projection?.window_map?.problems ?? []).filter((problem) =>
    problem.step === stepId && (problem.variant === null || problem.variant === variant) &&
    (index === undefined ? !/^payload\.blocks\.\d+\./.test(problem.path) : problem.path.startsWith(`payload.blocks.${index}.`)));

  function save(name: string, at: Place, patches: StudioProjectFilePatch['patches'], nextInputs?: typeof inputs) {
    if (!editable || !stepId || !document) return false;
    const land = (reason: string) => setRefusal({ scope, at, reason });
    failures.clear();
    setRefusal(undefined);
    try {
      const files: StudioProjectFilePatch[] = [{ address: { kind: 'document', id: document }, patches }];
      if (nextInputs) files.push({ address: { kind: 'step', id: stepId }, patches: [
        ProjectValueEditSchema.parse({ op: step?.inputs ? 'replace' : 'add', path: '/inputs', value: nextInputs }),
      ] });
      void editor.editFiles(name, files, { reviewedRevision: saved.revision }).then((settled) => {
        // The dialog has closed by the time the save settles, so its refusal goes to the step.
        if (settled.status === 'refused') failures.fail(settled.error, at === 'dialog' ? undefined : land);
      });
      return true;
    } catch (cause) {
      failures.fail(cause, land);
      return false;
    }
  }

  function setBlocks(name: string, at: Place, blocks: Block[], nextInputs?: typeof inputs) {
    return save(name, at, [{ op: 'replace', path: '/payload/blocks', value: blocks }], nextInputs);
  }
  const refusalAt = (at: Place) => refusal?.scope === scope && refusal.at === at
    ? <p role="alert">{refusal.reason}</p> : null;

  function changeBlock(index: number, block: Block) {
    const previous = report?.blocks[index];
    if (!previous) return;
    save('markdown' in block ? studioName('text') : studioName('caption'), `block:${index}`, [{
      op: 'replace', path: '/payload/blocks/' + index, value: block,
    }]);
  }

  function blockCommand(id: BlockAction, index: number) {
    const blocks = report?.blocks ?? [];
    const block = blocks[index];
    const target = index + (id === 'moveEarlier' ? -1 : 1);
    return bindStudioCommand(id, () => {
      if (id !== 'remove') {
        const reordered = blocks.slice();
        [reordered[index], reordered[target]] = [reordered[target], reordered[index]];
        if (setBlocks(studioName(id), `block:${index}`, reordered)) setSelection({ scope, index: target });
        return;
      }
      const remaining = blocks.filter((_, position) => position !== index);
      let nextInputs: typeof inputs | undefined;
      const role = blockRole(block);
      if (role !== undefined && Object.prototype.hasOwnProperty.call(inputs, role) &&
          !remaining.some((item) => blockRole(item) === role)) {
        nextInputs = { ...inputs };
        delete nextInputs[role];
      }
      if (setBlocks(studioName(id), `block:${index}`, remaining, nextInputs)) {
        setSelection(remaining.length ? { scope, index: Math.min(index, remaining.length - 1) } : undefined);
      }
    }, {
      enabled: applies && !!block && (id === 'remove' || target >= 0 && target < blocks.length),
      subject: block ? String(index + 1) : undefined,
    });
  }

  const blockActions = ['moveEarlier', 'moveLater', 'remove'] as const;
  const addText = bindStudioCommand('addText', () => {
    setRefusal(undefined);
    setDialog({ scope, revision: saved.revision, kind: 'text' });
  }, { enabled: applies });
  const addView = (kind: ReportViewKind) => bindStudioCommand(kind === 'table' ? 'addTable' : 'addFigure', () => {
    setViewChoice(null);
    setRefusal(undefined);
    setDialog({ scope, revision: saved.revision, kind });
  }, {
    enabled: applies && viewsOf(kind).length > 0,
  });
  const addFigure = addView('figure');
  const addTable = addView('table');
  const commands = focused && report ? [
    addText, addFigure, addTable,
    ...(selected === undefined ? [] : [
      fieldCommand('editBlockRuns', selected), fieldCommand('editRepeatLayout', selected),
      ...blockActions.map((id) => blockCommand(id, selected)),
    ]),
  ] : [];

  const adding = opened === 'table' ? addTable : opened === 'figure' ? addFigure : addText;

  function addBlock(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!opened || !report) return;
    const value = opened === 'text' ? new FormData(event.currentTarget).get('block') : viewChoice;
    if (typeof value !== 'string' || !value.trim()) return;
    let accepted: boolean;
    if (opened === 'text') {
      accepted = setBlocks(addText.label, 'dialog', [...report.blocks, { markdown: value }]);
    } else {
      const source = viewsOf(opened).find((view) => viewAddress(view) === value);
      if (!source) return;
      const existing = Object.entries(inputs).find(([, binding]) => {
        const reference = StepReferenceSchema.safeParse(binding);
        if (!reference.success) return false;
        const { step, element, product, where, checkpoint, variants } = reference.data;
        const pin = viewPin(where);
        return step === source.view.step && element === source.view.element &&
          product === source.view.product && checkpoint == null && variants == null && pin !== undefined &&
          JSON.stringify(pin) === JSON.stringify(viewPin(source.view.where));
      });
      const prefix = reportViewRole(source);
      let role = existing?.[0] ?? prefix;
      if (!existing) {
        for (let suffix = 2; Object.prototype.hasOwnProperty.call(inputs, role); suffix += 1) role = prefix + '-' + suffix;
      }
      accepted = setBlocks(adding.label, 'dialog', [...report.blocks, reportViewBlock(opened, role)], existing ? undefined : {
        ...inputs, [role]: source.view,
      });
    }
    if (accepted) {
      setSelection({ scope, index: report.blocks.length });
      setDialog(undefined);
    }
  }

  function action(command: StudioCommand) {
    return <Button key={command.id} {...commandAttributes(command)}
      disabled={!command.enabled} onClick={command.run}><StudioName id={command.name} /></Button>;
  }

  const body = report && <div className="mx-auto grid w-full max-w-3xl gap-4 p-4">
    {planned && <p role="status">{planned.status ? studioRunStatus(planned.status) : <UnreadStatusWord />}
      {planned.status === 'failed' && planned.reason
        && <span className="block text-shell-muted">{planned.reason}</span>}
    </p>}
    {planned && blockProblems().filter((problem) => problem.row == null || problem.row === planned.key.row)
      .map((problem, index) => <ProblemRow key={index} problem={problem} />)}
    {planned?.light?.changed && <ChangeRow change={planned.light.changed} />}
    {previewUrl && <SavedReportResult key={retained.job_id} url={previewUrl} />}
    <div className="flex flex-wrap items-end gap-3">
      <label className="grid min-w-36 flex-1 gap-1"><StudioName id="reportTitle" />
        <TextField defaultValue={report.title} key={scope + report.title} disabled={!editable}
          onBlur={({ currentTarget }) => {
            const title = currentTarget.value.trim() || report.title;
            currentTarget.value = title;
            if (title !== report.title) save(studioName('reportTitle'), 'title', [{ op: 'replace', path: '/payload/title', value: title }]);
          }}
          onKeyDown={(event) => { if (event.key === 'Enter') event.currentTarget.blur(); }} />
        {refusalAt('title')}
      </label>
      <label className="grid gap-1"><StudioName id="completeness" />
        <Select aria-label={studioName('completeness')} disabled={!editable} value={values!.completeness}
          items={[
            { value: 'complete', ...studioLabel('complete') },
            { value: 'allow_omissions', ...studioLabel('allowOmissions') },
          ]}
          onValueChange={(value) => save(studioName('completeness'), 'completeness', [{
            op: report.completeness === undefined ? 'add' : 'replace', path: '/payload/completeness', value,
          }])} />
        {refusalAt('completeness')}
      </label>
    </div>
    <ol className="grid gap-3" key={scope}>
      {report.blocks.map((block, index) => {
        const role = blockRole(block);
        const reference = role !== undefined ? StepReferenceSchema.safeParse(inputs[role]) : undefined;
        const runs = runChoices(block);
        return <li key={index} className="grid gap-2 rounded-surface border border-shell-divider p-3"
          onFocus={() => setSelection({ scope, index })}>
          {'markdown' in block ? <label className="grid gap-1"><StudioName id="text" />
            <TextArea disabled={!editable} defaultValue={block.markdown} key={block.markdown}
              onBlur={({ currentTarget }) => {
                const markdown = currentTarget.value;
                if (!markdown.trim()) currentTarget.value = block.markdown;
                else if (markdown !== block.markdown) changeBlock(index, { markdown });
              }} />
          </label> : <>
            <span className="font-medium">{reference?.success && reference.data.element
              ? referenceName(reference.data.step, reference.data.element, reference.data.unresolved) : role}</span>
            <label className="grid gap-1"><StudioName id="caption" />
              <TextField defaultValue={block.caption ?? ''} key={block.caption ?? ''} disabled={!editable}
                onBlur={({ currentTarget }) => {
                  const caption = currentTarget.value.trim() || null;
                  currentTarget.value = caption ?? '';
                  if (caption !== (block.caption ?? null)) changeBlock(index, { ...block, caption });
                }}
                onKeyDown={(event) => { if (event.key === 'Enter') event.currentTarget.blur(); }} />
            </label>
            {runs && <div className="flex flex-wrap gap-3">
              <label className="grid min-w-36 flex-1 gap-1"><StudioName id="blockRuns" />
                <Select id={runsField(index)} aria-label={studioName('blockRuns')} disabled={!editable} value={runs.value}
                  items={runs.items} onValueChange={(value) => chooseRuns(index, value)} />
              </label>
              {block.repeat && <label className="grid gap-1"><StudioName id="repeatLayout" />
                <Select id={layoutField(index)} aria-label={studioName('repeatLayout')} disabled={!editable}
                  value={block.repeat.layout ?? 'stacked'}
                  items={[
                    { value: 'stacked', ...studioLabel('stacked') },
                    { value: 'side_by_side', ...studioLabel('sideBySide') },
                  ]}
                  onValueChange={(value) => chooseLayout(index, value)} />
              </label>}
            </div>}
          </>}
          {blockProblems(index).map((problem, at) => <ProblemRow key={at} problem={problem} />)}
          {refusalAt(`block:${index}`)}
          <div className="flex flex-wrap gap-2">{blockActions.map((id) => action(blockCommand(id, index)))}</div>
        </li>;
      })}
    </ol>
    <div className="flex gap-2">{action(addText)}{action(addFigure)}{action(addTable)}</div>
  </div>;
  const overlay = opened && <Dialog ariaLabel={adding.label}
    manageFocus panelClassName="grid w-[min(28rem,90vw)] gap-3" onClose={() => setDialog(undefined)}>
    {refusalAt('dialog')}
    <form className="grid gap-2" onSubmit={addBlock}>
      {opened === 'text' ? <label className="grid gap-1"><StudioName id="text" />
        <TextArea name="block" required data-dialog-autofocus />
      </label> : <label className="grid gap-1"><StudioName id={opened === 'table' ? 'tables' : 'figures'} />
        <Select aria-label={studioName(opened === 'table' ? 'tables' : 'figures')} value={viewChoice} onValueChange={setViewChoice}
          items={viewsOf(opened).map((source) => ({ value: viewAddress(source), label: viewName(names, plan, source) }))} />
      </label>}
      <Button type="submit" className="justify-self-end"
        disabled={!editable || opened !== 'text' && (!adding.enabled || viewChoice === null)}>
        {adding.label}
      </Button>
    </form>
  </Dialog>;
  return { body, commands, overlay };
}
