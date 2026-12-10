// @vitest-environment jsdom
import { cleanup, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, expect, it } from 'vitest';
import { studioName } from '@/components/activity/studioVocabulary';
import type { Project, StudioProjectSnapshot } from '@/generated/studioContracts';
import type { ProjectEditController, ProjectEditSnapshot } from './projectEditController';
import { projectWindowPlan } from './projectWindowPlan';
import type { ShownPlan } from './shownPlan';
import { useManagedReport } from './useManagedReport';

afterEach(cleanup);
HTMLDialogElement.prototype.showModal = function showModal() { this.open = true; };
HTMLDialogElement.prototype.close = function close() { this.open = false; };

const hex = (number: number) => number.toString(16).padStart(64, '0');
const key = { variant: 'base', step: 'analyze', row: 'default' };
const project: Project = {
  steps: {
    analyze: { kind: 'analyze', label: 'Movement', base: { inline: {} } },
    report: { kind: 'report', label: 'Summary', base: { document: 'summary' } },
  },
  documents: { summary: { schema: 'feedbax.report_document.v1', label: 'Summary', payload: { title: 'Summary', blocks: [] } } },
};
const names = { base: { documents: { summary: 'Summary' }, steps: { analyze: 'Movement', report: 'Summary' } } };
const saved = {
  project_id: 'reach', revision: hex(1), presentation_revision: hex(2), semantic_root: hex(3), presentation: null,
  file_revisions: [], project, variant_names: names, report_values: { summary: { completeness: 'complete' } },
} satisfies StudioProjectSnapshot;
const snapshot = {
  saved, draft: project, outside: null, pending: 0, saving: false, error: null, undoName: null, redoName: null, planVersion: 0,
  configuration: { project: 'reach', store: 'results' },
} satisfies ProjectEditSnapshot;

/** The plan of the saved revision, whose figure `profile` of the Analyze step is labelled `label`. */
function plan(label: string): ShownPlan {
  return {
    revision: saved.revision, rows: [],
    window_map: {
      variants: [{ id: 'base', label: 'Base' }],
      steps: [
        { variant: 'base', step_id: 'analyze', label: 'Movement', kind: 'analyze', document_ids: {}, inputs: [] },
        { variant: 'base', step_id: 'report', label: 'Summary', kind: 'report', document_ids: {}, inputs: [] },
      ],
      rows: [{ key, name: 'default', label: 'default', status: 'not_run', on_run: 'settled', coordinates: {} }],
      edges: [], problems: [],
      analysis_elements: [{
        key, name: 'profile', label, kind: 'render', requests: [{ request_id: 'r' }],
        view: { step: 'analyze', element: 'profile', product: 'figure' },
      }],
    },
  };
}

function Report({ projection }: { projection: ShownPlan }) {
  const { body, overlay } = useManagedReport({
    editor: {} as ProjectEditController, failures: { clear() {}, fail() {} }, snapshot,
    plan: projectWindowPlan(project, names, projection, 'base'), names, projection, variant: 'base', stepId: 'report',
    wholeStep: true, focused: true,
  });
  return <>{body}{overlay}</>;
}

// Catches: the Add Figure picker naming a figure by a label other than the one the shown plan gives it, such as the
// label of an earlier revision or of the authored document.
it('names a Report view by its step and the label the shown plan gives its element, after the element is relabelled', async () => {
  const user = userEvent.setup();
  const { rerender } = render(<Report projection={plan('Speed profile')} />);
  rerender(<Report projection={plan('Velocity profile')} />);
  await user.click(screen.getByRole('button', { name: studioName('addFigure') }));
  await user.click(screen.getByRole('combobox', { name: studioName('figures') }));
  expect((await screen.findAllByRole('option')).map((option) => option.textContent)).toEqual(['Movement · Velocity profile']);
});
