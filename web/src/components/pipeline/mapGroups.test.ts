import { expect, it } from 'vitest';
import type { PlanStepView } from '@/features/pipeline/planView';
import { changedGroup, mapGroupId, mapGroups, mapScene, movedGroup, renamedGroup } from './mapGroups';
import { layoutPipelineMap } from './pipelineMapLayout';

function step(id: string, group: string | null, ...sources: string[]): PlanStepView {
  return {
    id, label: id, kind: 'evaluate', sweeps: [], runs: [], group,
    inputs: sources.map((source, index) => ({ id: `in-${index}`, label: `in-${index}`, sourceStepId: source })),
  };
}

const steps = [
  step('load', null), step('fit', 'Imported ensembles', 'load'), step('score', 'Imported ensembles', 'fit', 'load'),
  step('synthesize', 'Synthesis'), step('report', null, 'fit', 'score', 'synthesize'),
];
const names = (stored = [] as Parameters<typeof mapGroups>[1]) => mapGroups(steps, stored).map(({ name }) => name);

it('orders groups by the author\'s list, then the rest by their first step', () => {
  expect(names()).toEqual(['Imported ensembles', 'Synthesis']);
  expect(names([{ name: 'Synthesis' }, { name: 'Gone' }])).toEqual(['Synthesis', 'Imported ensembles']);
});

it('reads back what it stores, writing nothing for groups in their unlisted order and state', () => {
  const groups = mapGroups(steps);
  expect(changedGroup(groups, steps, 'Synthesis', { collapsed: false })).toEqual([]);
  const collapsed = changedGroup(groups, steps, 'Synthesis', { collapsed: true });
  expect(mapGroups(steps, collapsed).map(({ name, collapsed }) => [name, collapsed]))
    .toEqual([['Imported ensembles', false], ['Synthesis', true]]);
  const moved = movedGroup(groups, steps, 'Synthesis', -1)!;
  expect(names(moved)).toEqual(['Synthesis', 'Imported ensembles']);
  expect(movedGroup(mapGroups(steps, moved), steps, 'Synthesis', 1)).toEqual([]);
  expect(movedGroup(groups, steps, 'Synthesis', 1)).toBeUndefined();
});

it('keeps a renamed group\'s place and state, and a joined group\'s own', () => {
  const stored = [{ name: 'Synthesis', hidden: true as const }, { name: 'Imported ensembles', collapsed: true as const }];
  const groups = mapGroups(steps, stored);
  const renamed = renamedGroup(groups, steps, 'Synthesis', 'Controllers');
  const after = steps.map((each) => each.group === 'Synthesis' ? { ...each, group: 'Controllers' } : each);
  expect(mapGroups(after, renamed).map(({ name, hidden }) => [name, hidden])).toEqual([['Controllers', true], ['Imported ensembles', false]]);
  const joined = renamedGroup(groups, steps, 'Synthesis', 'Imported ensembles');
  const together = steps.map((each) => each.group === 'Synthesis' ? { ...each, group: 'Imported ensembles' } : each);
  expect(mapGroups(together, joined)).toMatchObject([{ name: 'Imported ensembles', collapsed: true, hidden: false }]);
});

it('merges a collapsed group\'s edges into one per neighbouring card, with their count, and draws none to a hidden step', () => {
  const layout = layoutPipelineMap({ steps, edges: [] });
  const scene = mapScene(layout, mapGroups(steps, [{ name: 'Imported ensembles', collapsed: true }, { name: 'Synthesis', hidden: true }]));
  const group = mapGroupId('Imported ensembles');
  expect(scene.steps.map(({ id }) => id)).toEqual(['load', 'report']);
  expect(scene.edges.map(({ from, to, count }) => [from, to, count]).sort()).toEqual([
    [group, 'report', 2], ['load', group, 2],
  ].sort());
});

// Catches: an isolated map drawing a collapsed card or an empty frame for a group none of whose steps it draws.
it('draws a group with only the steps the layout has, and not at all when it has none', () => {
  const shown = steps.filter(({ id }) => ['load', 'fit', 'report'].includes(id));
  const groups = mapGroups(steps, [{ name: 'Imported ensembles', collapsed: true }]);
  const scene = mapScene(layoutPipelineMap({ steps: shown, edges: [] }), groups);
  expect(scene.collapsed.map(({ name, steps: members }) => [name, members.map(({ id }) => id)])).toEqual([['Imported ensembles', ['fit']]]);
  expect(scene.frames).toEqual([]);
  expect(scene.order.filter(({ kind }) => kind === 'group')).toHaveLength(1);
});
