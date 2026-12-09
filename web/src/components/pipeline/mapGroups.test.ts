import { expect, it } from 'vitest';
import type { GroupPresentation } from '@/generated/studioContracts';
import type { PlanStepView } from '@/features/pipeline/planView';
import {
  changedGroup, dissolvedGroup, everyGroup, groupAt, groupDestinations, mapGroupId, mapGroups, mapScene, movedGroup,
  movedInto, renamedGroup, storedGroups, type GroupPath, type MapGroup, type Regrouping, type ShownGroup,
} from './mapGroups';
import { layoutPipelineMap } from './pipelineMapLayout';

function step(id: string, group: GroupPath, ...sources: string[]): PlanStepView {
  return {
    id, label: id, kind: 'evaluate', sweeps: [], runs: [], group,
    inputs: sources.map((source, index) => ({ id: `in-${index}`, label: `in-${index}`, sourceStepId: source })),
  };
}

const pilot = ['Hold pilot'];
const bank = ['Hold pilot', 'Test bank'];
const responses = ['Hold pilot', 'Test bank', 'Responses'];
const steps = [
  step('load', []), step('fit', pilot, 'load'), step('probe', bank, 'fit'), step('score', responses, 'probe'),
  step('push', responses, 'probe'), step('synthesize', ['Synthesis']), step('report', [], 'score', 'push', 'synthesize'),
];

/** What a tree reads as: each group's path, state and children, in order. */
function shown(groups: readonly MapGroup<Pick<PlanStepView, 'id' | 'group'>>[]): unknown {
  return groups.map(({ name, collapsed, hidden, groups: inner }) => [name, collapsed, hidden, shown(inner)]);
}

function applied<Step extends PlanStepView>(all: readonly Step[], change: Regrouping) {
  const after = all.map((each) => change.steps.has(each.id) ? { ...each, group: change.steps.get(each.id)! } : each);
  return { after, groups: mapGroups(after, change.groups) };
}

/** A small seeded generator, so that a failure names the trial that found it. */
function random(seed: number) {
  let state = seed;
  return (below: number) => {
    state = (state + 0x6d2b79f5) | 0;
    let mixed = Math.imul(state ^ (state >>> 15), 1 | state);
    mixed ^= mixed + Math.imul(mixed ^ (mixed >>> 7), 61 | mixed);
    return ((mixed ^ (mixed >>> 14)) >>> 0) % below;
  };
}

function generated(seed: number) {
  const next = random(seed);
  const names = ['A', 'B', 'C'];
  const all = Array.from({ length: 2 + next(8) }, (_, index) =>
    step(`s${index}`, Array.from({ length: next(4) }, () => names[next(names.length)])));
  const state = (group: MapGroup): ShownGroup => ({
    name: group.name, collapsed: next(3) === 0, hidden: next(4) === 0, groups: [...group.groups].sort(() => next(3) - 1).map(state),
  });
  return { all, tree: [...mapGroups(all)].sort(() => next(3) - 1).map(state) };
}

function removals(groups: readonly GroupPresentation[]): GroupPresentation[][] {
  return groups.flatMap((group, index) => [
    groups.filter((_, at) => at !== index),
    ...removals(group.groups ?? []).map((inner) => groups.map((each, at) => at === index ? { ...each, groups: inner } : each)),
  ]);
}

// Catches: a tree written that reads back as another order or state, or one that writes a node it need not.
it('stores the shortest tree that reads back as the groups shown, at every depth', () => {
  for (let seed = 1; seed <= 300; seed += 1) {
    const { all, tree } = generated(seed);
    const stored = storedGroups(tree, all);
    expect(shown(mapGroups(all, stored)), `seed ${seed}`).toEqual(shown(tree as never));
    for (const less of removals(stored)) expect(shown(mapGroups(all, less)), `seed ${seed}`).not.toEqual(shown(tree as never));
  }
});

it('orders each level by the author\'s list, then the rest by their first step, and nests by path', () => {
  const groups = mapGroups(steps, [{ name: 'Synthesis' }]);
  expect(groups.map(({ name }) => name)).toEqual(['Synthesis', 'Hold pilot']);
  const test = groupAt(groups, bank)!;
  expect(test.steps.map(({ id }) => id)).toEqual(['probe']);
  expect(test.allSteps.map(({ id }) => id)).toEqual(['probe', 'score', 'push']);
  expect(test.groups.map(({ path }) => path)).toEqual([responses]);
});

it('merges edges between the outermost collapsed ancestors of their ends, and draws none inside one', () => {
  const layout = layoutPipelineMap({ steps, edges: [] });
  const collapsed = mapGroups(steps, [{ name: 'Hold pilot', groups: [{ name: 'Test bank', collapsed: true }] }]);
  const scene = mapScene(layout, collapsed);
  const card = mapGroupId(bank);
  expect(scene.steps.map(({ id }) => id)).toEqual(['load', 'fit', 'synthesize', 'report']);
  expect(scene.edges.map(({ from, to, count }) => [from, to, count]).sort()).toEqual([
    ['fit', card, 1], [card, 'report', 2], ['load', 'fit', 1], ['synthesize', 'report', 1],
  ].sort());
  expect(scene.frames.map(({ path }) => path)).toEqual([pilot, ['Synthesis']]);
  expect(scene.collapsed.map(({ path }) => path)).toEqual([bank]);
  const outer = mapScene(layout, mapGroups(steps, [{ name: 'Hold pilot', collapsed: true, groups: [{ name: 'Test bank', collapsed: true }] }]));
  expect(outer.collapsed.map(({ path, allSteps }) => [path, allSteps.length])).toEqual([[pilot, 4]]);
  expect(outer.edges.map(({ from, to, count }) => [from, to, count]).sort()).toEqual([
    ['load', mapGroupId(pilot), 1], [mapGroupId(pilot), 'report', 2], ['synthesize', 'report', 1],
  ].sort());
});

it('keeps a child\'s collapsed state while its parent is collapsed, and hides a hidden group\'s whole subtree', () => {
  const both = mapGroups(steps, [{ name: 'Hold pilot', groups: [{ name: 'Test bank', collapsed: true }] }]);
  const closed = changedGroup(both, steps, pilot, { collapsed: true });
  const reopened = changedGroup(mapGroups(steps, closed), steps, pilot, { collapsed: false });
  expect(groupAt(mapGroups(steps, reopened), bank)!.collapsed).toBe(true);
  const hidden = mapScene(layoutPipelineMap({ steps, edges: [] }), mapGroups(steps, [{ name: 'Hold pilot', hidden: true }]));
  expect(hidden.steps.map(({ id }) => id)).toEqual(['load', 'synthesize', 'report']);
  expect([...hidden.frames, ...hidden.collapsed].map(({ path }) => path)).toEqual([['Synthesis']]);
});

it('moves a group among its siblings only', () => {
  const groups = mapGroups(steps);
  expect(movedGroup(groups, steps, bank, -1)).toBeUndefined();
  expect(mapGroups(steps, movedGroup(groups, steps, ['Synthesis'], -1)).map(({ name }) => name)).toEqual(['Synthesis', 'Hold pilot']);
});

it('carries a renamed or moved group\'s subtree and state, and joins one renamed onto a sibling', () => {
  const stored = [{ name: 'Hold pilot', groups: [{ name: 'Test bank', hidden: true as const, groups: [{ name: 'Responses', collapsed: true as const }] }] }];
  const groups = mapGroups(steps, stored);
  const renamed = applied(steps, renamedGroup(groups, steps, bank, 'Probes'));
  expect(renamed.after.find(({ id }) => id === 'score')!.group).toEqual(['Hold pilot', 'Probes', 'Responses']);
  expect(groupAt(renamed.groups, ['Hold pilot', 'Probes'])).toMatchObject({ hidden: true });
  expect(groupAt(renamed.groups, ['Hold pilot', 'Probes', 'Responses'])).toMatchObject({ collapsed: true });

  const moved = applied(steps, movedInto(groups, steps, bank, ['Synthesis']));
  expect(moved.after.find(({ id }) => id === 'push')!.group).toEqual(['Synthesis', 'Test bank', 'Responses']);
  expect(groupAt(moved.groups, ['Synthesis', 'Test bank', 'Responses'])).toMatchObject({ collapsed: true });
  expect(groupAt(moved.groups, ['Synthesis', 'Test bank'])).toMatchObject({ hidden: true });

  const sibling = [...steps, step('other', ['Hold pilot', 'Other'])];
  const withSibling = mapGroups(sibling, [{ name: 'Hold pilot', groups: [{ name: 'Other', collapsed: true }, { name: 'Test bank', hidden: true }] }]);
  const joined = applied(sibling, renamedGroup(withSibling, sibling, bank, 'Other'));
  const other = groupAt(joined.groups, ['Hold pilot', 'Other'])!;
  expect(other).toMatchObject({ collapsed: true, hidden: false });
  expect(other.allSteps.map(({ id }) => id).sort()).toEqual(['other', 'probe', 'push', 'score']);
  expect(groupAt(joined.groups, pilot)!.groups.map(({ name }) => name)).toEqual(['Other']);
});

it('dissolves a group into the one that holds it', () => {
  const dissolved = applied(steps, dissolvedGroup(mapGroups(steps), steps, bank));
  expect(dissolved.after.find(({ id }) => id === 'probe')!.group).toEqual(pilot);
  expect(dissolved.after.find(({ id }) => id === 'score')!.group).toEqual(['Hold pilot', 'Responses']);
});

it('offers no destination that is the group, beneath it, or where it already is', () => {
  const destinations = groupDestinations(mapGroups(steps), bank).map((path) => JSON.stringify(path));
  expect(destinations.sort()).toEqual([[], ['Synthesis']].map((path) => JSON.stringify(path)).sort());
  expect(everyGroup(mapGroups(steps)).length).toBe(4);
});

// Catches: an isolated map drawing a collapsed card or an empty frame for a group none of whose steps it draws.
it('draws a group with only the steps the layout has, and not at all when it has none', () => {
  const drawn = steps.filter(({ id }) => ['load', 'fit', 'probe', 'report'].includes(id));
  const groups = mapGroups(steps, [{ name: 'Hold pilot', groups: [{ name: 'Test bank', collapsed: true }] }]);
  const scene = mapScene(layoutPipelineMap({ steps: drawn, edges: [] }), groups);
  expect(scene.collapsed.map(({ path, allSteps }) => [path, allSteps.map(({ id }) => id)])).toEqual([[bank, ['probe']]]);
  expect(scene.frames.map(({ path }) => path)).toEqual([pilot]);
});
