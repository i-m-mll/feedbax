import { studioName } from '@/components/activity/studioVocabulary';
import type { PlanRunView, PlanStepView } from '@/features/pipeline/planView';
import type {
  CreateNamedDocument, CreateNamedStep, ReportBlock, ReportDocument, StepReference, StudioProjectWindowMapElement, StudioSavedTrainRuns,
} from '@/generated/studioContracts';
import { ProjectEditConflictError, type ProjectEditController } from './projectEditController';

import { blankDocuments, namedDocument, type UnnamedDocument } from './useProjectDocuments';
import { planVariants, selectedRowTerms, stepSourceRows } from './projectWindowPlan';
import { withSubsetTerms } from './selectionEdits';

type NamedStep = CreateNamedStep['step'];

/** Create the step and the document it is based on in one revision, so a failed attempt leaves neither. */
async function createManagedStep(
  editor: ProjectEditController,
  revision: string,
  sourceStepId: string,
  document: UnnamedDocument,
  step: Pick<NamedStep, 'kind' | 'inputs'>,
) {
  const { saved } = editor.getSnapshot();
  const sourceKind = step.kind === 'analyze' ? 'evaluate' : 'analyze';
  if (saved.revision !== revision || saved.project.steps?.[sourceStepId]?.kind !== sourceKind) throw new ProjectEditConflictError();
  const file = await namedDocument(editor, document, revision);
  const { id, label } = await editor.nameMember({ kind: 'step', step: step.kind }, revision);
  await editor.createFiles(studioName('newStep'), [
    { kind: 'document', ...file } as CreateNamedDocument,
    { kind: 'step', id, step: { ...step, label, base: { document: file.id } } },
  ], revision);
  return id;
}

export function analyzeInput(
  step: PlanStepView, runs: readonly PlanRunView[], projection: StudioSavedTrainRuns,
): StepReference | undefined {
  const variant = planVariants(projection)[0];
  if (!variant || !runs.length || runs.some((run) => run.variant !== variant)) return undefined;
  const where = selectedRowTerms(stepSourceRows(projection, step.id, variant), new Set(runs.map(({ id }) => id)));
  return where && withSubsetTerms({ step: step.id }, where);
}

export function createAnalyze(editor: ProjectEditController, revision: string, source: StepReference) {
  return createManagedStep(editor, revision, source.step, blankDocuments.analysis, {
    kind: 'analyze', inputs: { states: source },
  });
}

/** An Analyze view a Report can place: a figure or a table, with the reference a Report binds to its product. */
export type ReportViewSource = Omit<StudioProjectWindowMapElement, 'view'> & {
  view: NonNullable<StudioProjectWindowMapElement['view']>;
};
export type ReportViewKind = 'figure' | 'table';

export function isReportViewSource(element: StudioProjectWindowMapElement): element is ReportViewSource {
  return !!element.view;
}

/** Whether the view's product is a figure or a table. */
export function reportViewKind(source: ReportViewSource): ReportViewKind {
  return source.view.product === 'table' ? 'table' : 'figure';
}

export function reportViewRole(source: ReportViewSource) {
  return reportViewKind(source) + '-' + source.name;
}

/** The block that places the view bound to `role`. */
export function reportViewBlock(kind: ReportViewKind, role: string): ReportBlock {
  return kind === 'table' ? { table: role } : { figure: role };
}

export function createReport(editor: ProjectEditController, revision: string, source: ReportViewSource, title: string) {
  const schema = 'feedbax.report_document.v1';
  const role = reportViewRole(source);
  const payload: ReportDocument = { title, blocks: [reportViewBlock(reportViewKind(source), role)] };
  return createManagedStep(editor, revision, source.key.step, {
    schema,
    payload,
  }, {
    kind: 'report', inputs: { [role]: source.view },
  });
}
