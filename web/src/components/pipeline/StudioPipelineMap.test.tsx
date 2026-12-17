// @vitest-environment jsdom

import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import ELK from 'elkjs/lib/elk-api.js';
import { useState } from 'react';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import {
  studioAccessibleName,
  studioCountOf,
  studioName,
  studioRunStatus,
} from '@/components/activity/studioVocabulary';
import type { PlanRunView, PlanStepView, PlanView } from '@/features/pipeline/planView';
import { emptyPipelineSelection, type PipelineSelectionState } from '@/features/pipeline/selection';
import { bindStudioCommand } from '@/features/projectWindow/studioCommands';
import { setAppearance } from '@/appearance/appearance';
import { StepCardView, StudioPipelineMap, StudioPipelineMapDrawer, type StudioPipelineMapProps } from './StudioPipelineMap';
import { mapFoldId, mapGroups, type MapFold } from './mapGroups';
import everyGroupOpen from './fixtures/map-every-group-open.json';
import {
  mapMarkSize, type PipelineCardPresentation,
} from './pipelineMapLayout';

beforeEach(() => {
  vi.stubGlobal('ResizeObserver', class {
    observe() {}
    unobserve() {}
    disconnect() {}
  });
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

const rate = {
  id: 'rate',
  label: 'rate',
  values: [
    { id: 'low', label: 'rate 0.001', valueLabel: '0.001' },
    { id: 'mid', label: 'rate 0.003', valueLabel: '0.003' },
    { id: 'high', label: 'rate 0.009', valueLabel: '0.009' },
  ],
};
const seed = {
  id: 'seed',
  label: 'seed',
  values: [{ id: 'first', label: 'seed 1', valueLabel: '1' }, { id: 'second', label: 'seed 2', valueLabel: '2' }],
};
const curl = {
  id: 'curl',
  label: 'curl',
  values: [{ id: 'plain', label: 'curl 0', valueLabel: '0' }, { id: 'perturbed', label: 'curl 1', valueLabel: '1' }],
};

const train: PlanStepView = {
  id: 'train',
  label: 'reach',
  kind: 'train',
  sweeps: [rate, seed],
  runs: rate.values.flatMap((r) => seed.values.map((s): PlanRunView => ({
    id: `${r.id}-${s.id}`,
    label: `${s.label} · ${r.label}`,
    values: { rate: r.id, seed: s.id },
    status: 'not_run',
    state: 'not_run',
    results: [], onRun: 'submit',
  }))),
  inputs: [],
  statusCounts: { not_run: 6 },
};

async function mapWithState(
  plan: PlanView,
  props: Pick<StudioPipelineMapProps, 'mode' | 'drawerOpen' | 'newStepCommand' | 'cardMenuCommands' | 'groups'> = {},
) {
  const selectionChanged = vi.fn();
  const presentationChanged = vi.fn();
  function View() {
    const [state, setState] = useState(emptyPipelineSelection);
    const [presentation, setPresentation] = useState<Record<string, PipelineCardPresentation>>({});
    return (
      <StudioPipelineMap variant="base"
        {...props}
        plan={plan}
        state={state}
        onSelectionChange={(next) => {
          setState(next);
          selectionChanged(next);
        }}
        presentation={presentation}
        onPresentationChange={(stepId, next) => {
          setPresentation((prior) => ({ ...prior, [stepId]: next }));
          presentationChanged(stepId, next);
        }}
      />
    );
  }
  const view = render(<View />);
  // The cards are drawn once they are placed.
  await waitFor(() => expect(view.container.querySelector('[data-map-place][style*="hidden"]')).toBeNull());
  return { ...view, selectionChanged, presentationChanged };
}

const select = (label: string) => studioAccessibleName('select', label);
const mark = (coordinates: string) => select(`${coordinates} · ${studioRunStatus('not_run')}`);

it('keeps the step, sweep-value, and individual-run handles distinct', async () => {
  const onNewStep = vi.fn();
  const onNewSweep = vi.fn();
  const { selectionChanged } = await mapWithState({ steps: [train], edges: [] }, {
    newStepCommand: (source, subject) => bindStudioCommand('newStep', () => onNewStep(source), { subject }),
    cardMenuCommands: (id, subject) => [bindStudioCommand('newSweep', () => onNewSweep(id), { subject })],
  });
  const card = within(screen.getByRole('article'));
  const header = card.getByRole('button', { name: 'Select reach Train' });
  const first = card.getByRole('button', { name: mark('seed 1 · rate 0.003') });
  const second = card.getByRole('button', { name: mark('seed 2 · rate 0.003') });

  fireEvent.click(header);
  expect(header.getAttribute('aria-pressed')).toBe('true');
  expect(first.getAttribute('aria-pressed')).toBe('true');

  chooseValue(card, 'rate', '0.003');
  expect(header.getAttribute('aria-pressed')).toBe('false');
  expect(card.queryByText(studioCountOf(2, 6))).toBeNull();
  expect(first.getAttribute('aria-pressed')).toBe('true');
  expect(second.getAttribute('aria-pressed')).toBe('true');

  chooseValue(card, 'seed', '1', true);
  expect(first.getAttribute('aria-pressed')).toBe('true');
  expect(second.getAttribute('aria-pressed')).toBe('false');
  expect(first.closest('[role="gridcell"]')?.hasAttribute('data-map-group-cell')).toBe(true);
  expect(second.closest('[role="gridcell"]')?.hasAttribute('data-map-group-cell')).toBe(false);

  fireEvent.click(screen.getByRole('article'));
  expect(header.getAttribute('aria-pressed')).toBe('true');

  fireEvent.click(first);
  expect(header.getAttribute('aria-pressed')).toBe('false');
  fireEvent.click(second, { metaKey: true });
  const scope = { kind: 'rows', stepId: train.id, runIds: ['mid-first', 'mid-second'] };
  expect(selectionChanged).toHaveBeenLastCalledWith({
    selection: scope,
    focus: { stepId: train.id, runId: 'mid-second' },
  });

  fireEvent.click(card.getByRole('button', { name: studioAccessibleName('newStep', train.label) }));
  expect(onNewStep).toHaveBeenCalledWith({ stepId: train.id, selection: scope });
  fireEvent.click(card.getByRole('button', { name: studioAccessibleName('newSweep', train.label) }));
  expect(onNewSweep).toHaveBeenCalledWith(train.id);
});

function chooseValue(card: ReturnType<typeof within>, sweep: string, value: string, extend = false) {
  fireEvent.click(card.getByRole('button', { name: new RegExp(`^${studioAccessibleName('sweep', sweep)} `) }));
  fireEvent.click(screen.getByRole('menuitem', { name: value }), { metaKey: extend });
}

it('folds the sweeps after the first two into one mark per cell, named after the axis labels', async () => {
  const step: PlanStepView = {
    ...train,
    sweeps: [...train.sweeps, curl],
    runs: train.runs.flatMap((run) => curl.values.map((value) => ({
      ...run,
      id: `${run.id}-${value.id}`,
      values: { ...run.values, curl: value.id },
    }))),
    statusCounts: { not_run: 12 },
  };
  const { selectionChanged, presentationChanged } = await mapWithState({ steps: [step], edges: [] });
  const card = within(screen.getByRole('article'));
  const labels = card.getAllByRole('button', { name: /^Sweep / });
  expect(labels.map((label) => label.textContent)).toEqual(['↓\u00a0seed', '→\u00a0rate', '(curl\u00a0×2)']);
  expect(card.getAllByRole('gridcell')).toHaveLength(6);
  chooseValue(card, 'curl', '1');
  const aggregate = (coordinates: string) => select(
    `${coordinates} · 2 ${studioName('runs')} · 2 ${studioRunStatus('not_run')} · ${studioCountOf(1, 2)}`,
  );
  expect(card.getByRole('button', { name: aggregate('seed 1 · rate 0.003') }).getAttribute('aria-pressed')).toBe('mixed');

  // Dragging curl onto rate's place draws them exchanged, and the marks regrouped, before the release saves the order.
  labels.forEach((label, index) => {
    vi.spyOn(label, 'getBoundingClientRect').mockReturnValue(new DOMRect(index * 50, 0, 40, 16));
  });
  const pointer = { pointerId: 1, button: 0 };
  fireEvent.pointerDown(labels[2], { ...pointer, clientX: 110, clientY: 8 });
  fireEvent.pointerMove(window, { ...pointer, clientX: 70, clientY: 8 });
  expect(card.getAllByRole('button', { name: /^Sweep / }).map((label) => label.textContent))
    .toEqual(['↓\u00a0seed', '→\u00a0curl', '(rate\u00a0×3)']);
  expect(card.getAllByRole('gridcell')).toHaveLength(4);
  expect(presentationChanged).not.toHaveBeenCalled();
  fireEvent.pointerUp(window, { ...pointer, clientX: 70, clientY: 8 });
  // The release's own click is swallowed within its task; the next click is the person's.
  await new Promise((resolve) => setTimeout(resolve));
  expect(presentationChanged).toHaveBeenLastCalledWith(train.id, { sweepOrder: [seed.id, curl.id, rate.id] });
  expect(card.getAllByRole('button', { name: /^Sweep / }).map((label) => label.textContent))
    .toEqual(['↓\u00a0seed', '→\u00a0curl', '(rate\u00a0×3)']);
  expect(card.getAllByRole('gridcell')).toHaveLength(4);
  fireEvent.click(card.getByRole('button', { name: select(`seed 1 · curl 0 · 3 ${studioName('runs')} · 3 ${studioRunStatus('not_run')}`) }));
  expect(selectionChanged).toHaveBeenLastCalledWith({
    selection: {
      kind: 'values',
      stepId: train.id,
      terms: [
        { sweepId: seed.id, valueIds: ['first'] },
        { sweepId: curl.id, valueIds: ['plain'] },
      ],
    },
    focus: null,
  });
});

it('shrinks marks to the largest of three sizes at which both directions fit, and scrolls only past the smallest', () => {
  expect(mapMarkSize(11, 1).id).toBe('full');
  expect(mapMarkSize(12, 1).id).toBe('small');
  expect(mapMarkSize(22, 11).id).toBe('small');
  expect(mapMarkSize(23, 1).id).toBe('smallest');
  expect(mapMarkSize(45, 43).id).toBe('smallest');
  expect(mapMarkSize(60, 60).id).toBe('smallest');
});

it('draws the input subset and follows only linked runs into the drawer and direct step neighbors', async () => {
  const evalStep: PlanStepView = {
    id: 'eval',
    label: 'perturbations',
    kind: 'evaluate',
    sweeps: [],
    runs: [{ id: 'eval-1', label: 'perturbation', values: {}, status: 'not_run', state: 'not_run', results: [], onRun: 'submit' }],
    inputs: [{
      id: 'model',
      sourceLabel: train.label,
      sourceStepId: train.id,
      subset: { terms: ['rate 0.003'], count: { chosen: 2, total: 6 } },
    }],
    statusCounts: { not_run: 1 },
  };
  const report: PlanStepView = {
    ...evalStep,
    id: 'report',
    label: 'summary',
    kind: 'report',
    runs: [{ id: 'report-1', label: 'summary', values: {}, status: 'not_run', state: 'not_run', results: [], onRun: 'submit' }],
    inputs: [{ id: 'results', sourceStepId: evalStep.id }],
  };
  const unrelated: PlanStepView = { ...train, id: 'unrelated', label: 'baseline' };
  const plan = {
    steps: [report, unrelated, evalStep, train],
    edges: [
      { from: { stepId: train.id, runId: 'mid-first' }, to: { stepId: evalStep.id, runId: 'eval-1' } },
      { from: { stepId: evalStep.id, runId: 'eval-1' }, to: { stepId: report.id, runId: 'report-1' } },
    ],
  };
  const view = await mapWithState(plan, { drawerOpen: true });
  const card = within(screen.getByRole('article', { name: studioAccessibleName('train', train.label) }));
  const evaluation = within(screen.getByRole('article', { name: studioAccessibleName('evaluate', evalStep.label) }));
  expect(evaluation.getByText('rate 0.003')).toBeTruthy();
  expect(evaluation.getByText(studioCountOf(2, 6))).toBeTruthy();
  expect(view.container.querySelectorAll('path[data-map-edge]')).toHaveLength(2);
  const drawer = within(screen.getByRole('navigation', { name: studioName('steps') }));
  const row = (label: string, count: number) => drawer.getByRole('treeitem', { name: new RegExp('^' + label) })
    .getAttribute('aria-description') === studioCountOf(count, 1);
  fireEvent.click(card.getByRole('button', { name: mark('seed 1 · rate 0.003') }));
  expect(evaluation.getByRole('button', { name: mark('perturbation') }).getAttribute('data-map-focus')).toBe('downstream');
  expect(view.container.querySelectorAll('[data-map-emphasis="strong"]')).toHaveLength(2);
  expect(row('perturbations', 1)).toBe(true);
  expect(row('summary', 1)).toBe(true);
  fireEvent.click(card.getByRole('button', { name: mark('seed 1 · rate 0.001') }));
  expect(view.container.querySelectorAll('[data-map-focus], [data-map-emphasis="strong"]')).toHaveLength(0);
  expect(row('perturbations', 0)).toBe(true);
  expect(row('summary', 0)).toBe(true);
  view.unmount();

  const onSelectionChange = vi.fn();
  const state: PipelineSelectionState = { selection: { kind: 'steps', stepIds: [evalStep.id] }, focus: null };
  render(<StudioPipelineMap variant="base" mode="line" plan={plan} state={state} onSelectionChange={onSelectionChange} />);
  const buttons = screen.getAllByRole('button');
  expect(buttons).toEqual([
    screen.getByRole('button', { name: 'Select reach Train' }),
    screen.getByRole('button', { name: `${select(evalStep.label)} Evaluate` }),
    screen.getByRole('button', { name: `${select(report.label)} Report` }),
  ]);
  fireEvent.click(buttons[2]);
  expect(onSelectionChange).toHaveBeenCalledWith({
    selection: { kind: 'steps', stepIds: [report.id] }, focus: null,
  });
});

it('ends the drawer of an empty project with its add row', () => {
  const onNewStep = vi.fn();
  render(<StudioPipelineMapDrawer plan={{ steps: [], edges: [] }} state={emptyPipelineSelection} onSelectionChange={vi.fn()}
    newStepCommand={() => bindStudioCommand('newStep', onNewStep)} />);
  const drawer = within(screen.getByRole('navigation', { name: studioName('steps') }));
  fireEvent.keyDown(drawer.getByRole('button', { name: studioName('newStep') }), { key: 'Enter' });
  expect(onNewStep).toHaveBeenCalledWith();
});

it('marks a drawer row with its worst state, and choosing the mark selects those runs', () => {
  const runs = train.runs.map((run, index): PlanRunView => index < 2 ? { ...run, status: 'failed', state: 'failed' } : run);
  const step = { ...train, runs, statusCounts: { failed: 2, not_run: 4 } };
  const onSelectionChange = vi.fn();
  render(<StudioPipelineMapDrawer plan={{ steps: [step], edges: [] }} state={emptyPipelineSelection} onSelectionChange={onSelectionChange} />);
  const drawer = within(screen.getByRole('navigation', { name: studioName('steps') }));
  fireEvent.click(drawer.getByRole('button', { name: `2 ${studioRunStatus('failed')}` }));
  expect(onSelectionChange).toHaveBeenCalledTimes(1);
  expect(onSelectionChange).toHaveBeenCalledWith({
    selection: { kind: 'rows', stepId: train.id, runIds: [runs[0].id, runs[1].id] }, focus: null,
  });
});

// Catches: one last-seen status drawn for a step whose runs had several, or in only one of the two places.
it.each([
  ['its runs agree', 'stale', ['stale', 'stale']],
  ['its runs differ', 'succeeded', []],
  ['one of its runs has none', undefined, []],
] as const)('draws what a step was last seen with on its drawer row and compact card only when its runs agree: %s', (_, first, drawn) => {
  const at = Date.parse('2026-11-30T09:00:00Z');
  const runs = train.runs.map((run, index): PlanRunView => {
    const status = index ? 'stale' : first;
    return { ...run, status: undefined, state: undefined, seen: status && { status, at } };
  });
  const step: PlanStepView = { ...train, runs, statusCounts: undefined };
  const { container } = render(<>
    <StudioPipelineMapDrawer plan={{ steps: [step], edges: [] }} state={emptyPipelineSelection} onSelectionChange={vi.fn()} />
    <StepCardView step={step} selection={null} presentation={{}} applySelection={vi.fn()} chooseStep={vi.fn()} compact dimmed={false} />
  </>);
  const seen = [...container.querySelectorAll<HTMLElement>('[data-status-seen]')];
  expect(seen.map((mark) => mark.dataset.statusSeen)).toEqual(drawn);
  expect(container.querySelectorAll('[data-status-mark]')).toHaveLength(0);
});

it('lights the lineage of every selected run, not only the last one clicked', async () => {
  const probe = { id: 'probe', label: 'probe', values: [{ id: 'x', label: 'probe x', valueLabel: 'x' }, { id: 'y', label: 'probe y', valueLabel: 'y' }] };
  const evaluate: PlanStepView = {
    id: 'probes', label: 'probes', kind: 'evaluate', sweeps: [probe],
    runs: probe.values.map((value): PlanRunView => ({
      id: `probe-${value.id}`, label: value.label, values: { probe: value.id }, status: 'not_run', state: 'not_run', results: [], onRun: 'submit',
    })),
    inputs: [{ id: 'model', sourceStepId: train.id }],
    statusCounts: { not_run: 2 },
  };
  await mapWithState({
    steps: [train, evaluate],
    edges: [
      { from: { stepId: train.id, runId: 'mid-first' }, to: { stepId: evaluate.id, runId: 'probe-x' } },
      { from: { stepId: train.id, runId: 'mid-second' }, to: { stepId: evaluate.id, runId: 'probe-y' } },
    ],
  });
  const card = within(screen.getByRole('article', { name: studioAccessibleName('train', train.label) }));
  const probes = within(screen.getByRole('article', { name: studioAccessibleName('evaluate', evaluate.label) }));
  fireEvent.click(card.getByRole('button', { name: mark('seed 1 · rate 0.003') }));
  fireEvent.click(card.getByRole('button', { name: mark('seed 2 · rate 0.003') }), { metaKey: true });
  for (const value of ['x', 'y']) {
    expect(probes.getByRole('button', { name: mark(`probe ${value}`) }).getAttribute('data-map-focus')).toBe('downstream');
  }
});

it('selects a wire by the input it fills, draws it selected, and selects a wire no input stores as one', async () => {
  const run = (id: string): PlanRunView => ({ id, label: id, values: {}, status: 'not_run', state: 'not_run', results: [], onRun: 'submit' });
  const reader: PlanStepView = { ...train, id: 'reader', kind: 'evaluate', sweeps: [], runs: [run('r')], statusCounts: {},
    inputs: [{ id: 'subject', sourceStepId: train.id }] };
  const after: PlanStepView = { ...reader, id: 'after', kind: 'analyze', runs: [run('a')], inputs: [] };
  const view = await mapWithState({ steps: [train, reader, after], edges: [
    { from: { stepId: reader.id, runId: 'r' }, to: { stepId: after.id, runId: 'a' } },
  ] });
  const hits = [...view.container.querySelectorAll<SVGPathElement>('path[data-map-wire-hit]')];
  expect(hits).toHaveLength(2);
  const selectedEdges = () => [...view.container.querySelectorAll('path[data-map-selected]')];
  expect(selectedEdges()).toHaveLength(0);
  for (const hit of hits) fireEvent.click(hit);
  expect(view.selectionChanged.mock.calls.map(([state]) => state)).toEqual(expect.arrayContaining([
    { selection: null, focus: null, wire: { source: train.id, reader: reader.id, inputId: 'subject' } },
    { selection: null, focus: null, wire: { source: reader.id, reader: after.id, inputId: null } },
  ]));
  expect(selectedEdges()).toHaveLength(1);
  fireEvent.click(view.container.querySelector(`[data-map-step="${train.id}"] button[data-canvas-focus]`)!);
  expect(selectedEdges()).toHaveLength(0);
});

// Catches: grouped steps listed outside their heading, a heading whose counts are not its steps', or choosing a
// heading selecting nothing.
it('lists a group\'s steps under its heading, then its child groups, and choosing the heading selects every step beneath it', () => {
  const grouped = (id: string, group: string[], failed: number): PlanStepView => ({
    ...train, id, label: id, group, statusCounts: { failed, not_run: 6 - failed },
  });
  const steps = [grouped('score', ['Imported ensembles', 'Scores'], 2), grouped('fit', ['Imported ensembles'], 1), { ...train, group: [] }];
  const onSelectionChange = vi.fn();
  const groups = {
    groups: mapGroups(steps), commands: () => [], rename: vi.fn(), renaming: null, renamed: vi.fn(),
  };
  render(<StudioPipelineMapDrawer plan={{ steps, edges: [] }} state={emptyPipelineSelection}
    onSelectionChange={onSelectionChange} groups={groups} />);
  const drawer = screen.getByRole('navigation', { name: studioName('steps') });
  const rows = within(drawer).getAllByRole('treeitem');
  expect(rows.map((row) => row.getAttribute('aria-level'))).toEqual(['1', '1', '2', '2', '3']);
  expect(rows[2].textContent).toContain('fit');
  const heading = rows[1];
  expect(within(heading).getByLabelText(studioRunStatus('failed')).parentElement!.textContent).toBe('3');
  fireEvent.click(within(heading).getByText('Imported ensembles'));
  expect(onSelectionChange).toHaveBeenLastCalledWith({ selection: { kind: 'steps', stepIds: ['score', 'fit'] }, focus: null });
});

it('isolates a step with what it reads and what reads it, and not the other readers of its sources', () => {
  const step = (id: string, kind: PlanStepView['kind'], source?: string): PlanStepView => ({
    id, label: id, kind, sweeps: [], runs: [], statusCounts: {},
    inputs: source ? [{ id: 'subject', sourceStepId: source, sourceLabel: source }] : [],
  });
  const plan = { edges: [], steps: [step('train', 'train'), step('evaluate', 'evaluate', 'train'),
    step('report', 'report', 'evaluate'), step('probe', 'evaluate', 'train'), step('train-2', 'train')] };
  const leave = bindStudioCommand('showAllSteps', () => {});
  const drawn = (reach: 'lineage' | 'upstream' | 'downstream') => {
    const { container, unmount } = render(<StudioPipelineMap variant="base" plan={plan} state={emptyPipelineSelection}
      onSelectionChange={() => {}} isolation={{ view: { stepId: 'evaluate', reach, unfolded: [] }, leave, unfold: () => leave }} />);
    const ids = [...container.querySelectorAll<HTMLElement>('[data-map-step]')].map((card) => card.dataset.mapStep).sort();
    unmount();
    return ids;
  };
  expect(drawn('lineage')).toEqual(['evaluate', 'report', 'train']);
  expect(drawn('upstream')).toEqual(['evaluate', 'train']);
  expect(drawn('downstream')).toEqual(['evaluate', 'report']);
});

// Catches: hiding a group leaving a visible reader with no sign of what it reads.
it('names a hidden step on the card of a visible step that reads it', () => {
  const step = (id: string, group: string[], source?: string): PlanStepView => ({
    id, label: id, kind: 'evaluate', sweeps: [], runs: [], statusCounts: {}, group,
    inputs: source ? [{ id: 'subject', sourceStepId: source, sourceLabel: source }] : [],
  });
  const steps = [step('fit', ['Imported', 'Fits']), step('score', [], 'fit')];
  const groups = {
    groups: mapGroups(steps, [{ name: 'Imported', hidden: true }]), commands: () => [], rename: vi.fn(), renaming: null, renamed: vi.fn(),
  };
  const { container } = render(<StudioPipelineMap variant="base" plan={{ steps, edges: [] }} state={emptyPipelineSelection}
    onSelectionChange={() => {}} groups={groups} />);
  expect(container.querySelector('[data-map-step="fit"]')).toBeNull();
  const reader = container.querySelector<HTMLElement>('[data-map-step="score"]')!;
  expect(within(reader).getByLabelText(studioName('hiddenStep')).parentElement!.textContent).toBe('fit');
});

// Catches: a selection that lays the map out again, a change of the wire setting that lays it out more than once or
// not at all, or a selected step's wires left inside the wire between groups.
it('lays the map out once when the wire setting changes, never on a selection, and draws a selected step\'s own wires', async () => {
  document.documentElement.dataset.home = 'none';
  const layouts = vi.spyOn(ELK.prototype, 'layout');
  const run = (id: string): PlanRunView => ({ id, label: id, values: {}, status: 'not_run', state: 'not_run', results: [], onRun: 'submit' });
  const step = (id: string, group: string, sources: string[]): PlanStepView => ({
    ...train, id, label: id, kind: sources.length ? 'evaluate' : 'train', group: [group], sweeps: [], runs: [run(`${id}-1`)],
    statusCounts: {}, inputs: sources.map((source) => ({ id: `from-${source}`, sourceStepId: source })),
  });
  const steps = [step('w-a', 'Sources', []), step('w-b', 'Sources', []), step('w-c', 'Readers', ['w-a', 'w-b']), step('w-d', 'Readers', ['w-a'])];
  const groups = { groups: mapGroups(steps), commands: () => [], rename: vi.fn(), renaming: null, renamed: vi.fn() };
  const view = await mapWithState({ steps, edges: [] }, { groups });
  const hits = () => [...view.container.querySelectorAll('path[data-map-wire-hit]')].length;
  await waitFor(() => expect(view.container.querySelector('[data-map-edge-count="3"]')).not.toBeNull());
  expect(hits()).toBe(0);

  const before = layouts.mock.calls.length;
  fireEvent.click(view.container.querySelector('[data-map-step="w-c"] button[data-canvas-focus]')!);
  await waitFor(() => expect(hits()).toBe(2));
  expect(view.container.querySelector('[data-map-edge-count="3"]')!.getAttribute('data-map-emphasis')).toBe('faint');
  expect(layouts.mock.calls.length).toBe(before);

  act(() => setAppearance(window, 'wires', 'each'));
  await waitFor(() => expect(view.container.querySelector('[data-map-edge-count]')).toBeNull());
  expect(hits()).toBe(3);
  expect(layouts.mock.calls.length).toBe(before + 1);
  window.__FEEDBAX_SETTINGS__ = {};
  delete document.documentElement.dataset.home;
});

// Catches: a selection that draws the selected card at another size, which moves cards and lays the map out again.
it.each(['compact', 'full'] as const)('moves no card and lays out nothing when a step is selected on a %s map', async (density) => {
  const layouts = vi.spyOn(ELK.prototype, 'layout');
  // Each card is as wide as it is drawn, and taller drawn full; a compact map's region is smaller than its cards.
  vi.spyOn(HTMLElement.prototype, 'offsetWidth', 'get').mockImplementation(function (this: HTMLElement) {
    return parseFloat(this.style.width) || 0;
  });
  vi.spyOn(HTMLElement.prototype, 'offsetHeight', 'get').mockImplementation(function (this: HTMLElement) {
    return this.dataset.mapDensity === 'full' ? 140 : 60;
  });
  if (density === 'compact') {
    vi.spyOn(Element.prototype, 'clientWidth', 'get').mockReturnValue(200);
    vi.spyOn(Element.prototype, 'clientHeight', 'get').mockReturnValue(200);
  }
  const step = (id: string, group: string, sources: string[]): PlanStepView => ({
    ...train, id, label: id, kind: sources.length ? 'evaluate' : 'train', group: [group], sweeps: [], runs: [],
    statusCounts: {}, inputs: sources.map((source) => ({ id: `from-${source}`, sourceStepId: source })),
  });
  const steps = [step('w-a', 'Sources', []), step('w-b', 'Sources', []), step('w-c', 'Readers', ['w-a', 'w-b']), step('w-d', 'Readers', ['w-a'])];
  const groups = { groups: mapGroups(steps), commands: () => [], rename: vi.fn(), renaming: null, renamed: vi.fn() };
  const view = await mapWithState({ steps, edges: [] }, { groups });
  const card = (id: string) => view.container.querySelector<HTMLElement>(`[data-map-step="${id}"]`)!;
  await waitFor(() => expect(card('w-c').dataset.mapDensity).toBe(density));
  const places = () => Object.fromEntries([...view.container.querySelectorAll<HTMLElement>('[data-map-place]')]
    .map((place) => [place.dataset.mapPlace, place.style.transform]));
  const settle = () => act(() => new Promise((done) => setTimeout(done, 50)));
  await settle();
  const before = { places: places(), layouts: layouts.mock.calls.length };

  fireEvent.click(card('w-c').querySelector('button[data-canvas-focus]')!);
  await waitFor(() => expect(view.container.querySelectorAll('path[data-map-wire-hit]')).toHaveLength(2));
  await settle();
  expect(card('w-c').dataset.mapDensity).toBe(density);
  expect(places()).toEqual(before.places);
  expect(layouts.mock.calls.length).toBe(before.layouts);
});

// Catches: Isolate drawing a step's whole lineage, a neighbour folded away, or a fold for more than one group or side.
it('isolates a captured step as the step, its neighbours, and one card for each group and side, which unfolds into its steps', async () => {
  const steps: PlanStepView[] = everyGroupOpen.steps.map(({ id, group, inputs }) => ({
    id, label: id, kind: 'analyze', sweeps: [], runs: [], statusCounts: {}, group,
    inputs: inputs.map(({ id: input, source }) => ({ id: input ?? `${source}-${id}`, sourceStepId: source, sourceLabel: source })),
  }));
  const groups = { groups: mapGroups(steps), commands: () => [], rename: vi.fn(), renaming: null, renamed: vi.fn() };
  const leave = bindStudioCommand('showAllSteps', () => {});
  function Isolated() {
    const [unfolded, setUnfolded] = useState<string[]>([]);
    return <StudioPipelineMap variant="base" plan={{ steps, edges: [] }} state={emptyPipelineSelection} onSelectionChange={() => {}} groups={groups}
      isolation={{ view: { stepId: 'gamma-axis', reach: 'lineage', unfolded }, leave,
        unfold: (fold: MapFold) => bindStudioCommand('unfold', () => setUnfolded((shown) => [...shown, fold.id]), { instance: fold.id }) }} />;
  }
  const { container } = render(<Isolated />);
  await waitFor(() => expect(container.querySelector('[data-map-place][style*="hidden"]')).toBeNull());
  const drawn = () => [...container.querySelectorAll<HTMLElement>('[data-map-card]')].map((card) => card.dataset.mapStep!);
  const folds = () => [...container.querySelectorAll<HTMLElement>('[data-map-fold]')].map((card) => card.dataset.mapStep!);
  const networks = mapFoldId(['Hold pilot', 'Networks'], 'upstream');
  expect(drawn().filter((id) => !folds().includes(id)).sort()).toEqual(
    ['gamma-axis', 'reference-test-responses', 'test-responses', 'test-responses-modulated', 'test-responses-modulated-frozen']);
  expect(folds().sort()).toEqual([networks, mapFoldId(['Hold pilot', 'References'], 'upstream'), mapFoldId(['Hold pilot', 'Test bank'], 'upstream')].sort());

  fireEvent.click(container.querySelector(`[data-map-step='${networks}'] button`)!);
  await waitFor(() => expect(folds()).not.toContain(networks));
  await waitFor(() => expect(container.querySelector('[data-map-place][style*="hidden"]')).toBeNull());
  expect(drawn().filter((id) => !folds().includes(id))).toHaveLength(5 + 8);
});
