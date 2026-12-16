import { expect, it, vi } from 'vitest';
import type { GroupPresentation } from '@/generated/studioContracts';
import type { PlanStepView } from '@/features/pipeline/planView';
import { groupCommands, stepGroupCommands, type GroupEditing } from '@/features/projectFolder/groupCommands';
import {
  closedOtherGroups, dissolvedGroup, everyGroup, groupAt, groupDestinations, groupKey, mapGroupId, mapGroups,
  mapScene, movedGroup, movedInto, renamedGroup, storedGroups, withGroupsOpen, type GroupPath, type MapGroup, type Regrouping,
  type ShownGroup,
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

/** What a tree reads as: each group's path, stored state and children, in order. */
function shown(groups: readonly MapGroup<Pick<PlanStepView, 'id' | 'group'>>[]): unknown {
  return groups.map(({ name, hidden, groups: inner }) => [name, hidden, shown(inner)]);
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
    name: group.name, hidden: next(4) === 0, groups: [...group.groups].sort(() => next(3) - 1).map(state),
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
  const scene = mapScene(layout, mapGroups(steps));
  const card = mapGroupId(bank);
  expect(scene.steps.map(({ id }) => id)).toEqual(['load', 'fit', 'synthesize', 'report']);
  expect(scene.edges.map(({ from, to, count }) => [from, to, count]).sort()).toEqual([
    ['fit', card, 1], [card, 'report', 2], ['load', 'fit', 1], ['synthesize', 'report', 1],
  ].sort());
  expect(scene.frames.map(({ path }) => path)).toEqual([pilot, ['Synthesis']]);
  expect(scene.collapsed.map(({ path }) => path)).toEqual([bank]);
  const outer = mapScene(layout, mapGroups(steps, [], { [groupKey(pilot)]: false }));
  expect(outer.collapsed.map(({ path, allSteps }) => [path, allSteps.length])).toEqual([[pilot, 4]]);
  expect(outer.edges.map(({ from, to, count }) => [from, to, count]).sort()).toEqual([
    ['load', mapGroupId(pilot), 1], [mapGroupId(pilot), 'report', 2], ['synthesize', 'report', 1],
  ].sort());
});

// Catches: an inner group opening by default, or a state equal to the default, or of a group now gone, being kept.
it('opens an outer group and closes an inner one by default, and keeps only the groups opened or closed against that', () => {
  const groups = mapGroups(steps);
  expect(everyGroup(groups).map(({ path, collapsed }) => [path, collapsed])).toEqual([
    [pilot, false], [bank, true], [responses, true], [['Synthesis'], false],
  ]);
  const opened = withGroupsOpen(groups, { [groupKey(['Gone'])]: false }, [[bank, true], [pilot, true], [['Synthesis'], false]]);
  expect(opened).toEqual({ [groupKey(bank)]: true, [groupKey(['Synthesis'])]: false });
  const closed = withGroupsOpen(groups, opened, [[pilot, false]]);
  const reopened = withGroupsOpen(groups, closed, [[pilot, true]]);
  expect(groupAt(mapGroups(steps, [], reopened), bank)!.collapsed).toBe(false);
});

// Catches: Close Other Groups closing the group it runs on or one holding it, leaving another open, or writing a state
// that closing the others by hand would not.
it('closes every group but the one it runs on and those holding it, as closing them by hand does', () => {
  const groups = mapGroups(steps);
  const opened = withGroupsOpen(groups, {}, [[bank, true], [responses, true]]);
  const others = closedOtherGroups(mapGroups(steps, [], opened), opened, bank);
  expect(everyGroup(mapGroups(steps, [], others)).filter(({ collapsed }) => !collapsed).map(({ path }) => path)).toEqual([pilot, bank]);
  expect(others).toEqual(withGroupsOpen(groups, opened, [[responses, false], [['Synthesis'], false]]));
});

// Catches: opening, closing or Close Other Groups saving the project, which would make a revision.
it('opens and closes groups in the window only', () => {
  const open = vi.fn();
  const editing: GroupEditing = {
    steps, groups: mapGroups(steps), editable: true, opened: {}, open,
    regroup: vi.fn(), present: vi.fn(), startRename: vi.fn(),
  };
  const commands = [
    ...groupCommands(editing, groupAt(editing.groups, bank)!), ...stepGroupCommands(editing, [steps[2]]),
  ].filter(({ id }) => id === 'collapseGroup' || id === 'closeOtherGroups');
  expect(commands.map(({ id }) => id).sort()).toEqual(['closeOtherGroups', 'closeOtherGroups', 'collapseGroup']);
  for (const command of commands) command.run();
  expect(open).toHaveBeenCalledTimes(3);
  expect(open.mock.calls[0][0]).toEqual({ [groupKey(bank)]: true });
  expect(editing.present).not.toHaveBeenCalled();
  expect(editing.regroup).not.toHaveBeenCalled();
});

it('hides a hidden group\'s whole subtree', () => {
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
  const stored = [{ name: 'Hold pilot', groups: [{ name: 'Test bank', hidden: true as const, groups: [{ name: 'Responses', hidden: true as const }] }] }];
  const groups = mapGroups(steps, stored);
  const renamed = applied(steps, renamedGroup(groups, steps, bank, 'Probes'));
  expect(renamed.after.find(({ id }) => id === 'score')!.group).toEqual(['Hold pilot', 'Probes', 'Responses']);
  expect(groupAt(renamed.groups, ['Hold pilot', 'Probes'])).toMatchObject({ hidden: true });
  expect(groupAt(renamed.groups, ['Hold pilot', 'Probes', 'Responses'])).toMatchObject({ hidden: true });

  const moved = applied(steps, movedInto(groups, steps, bank, ['Synthesis']));
  expect(moved.after.find(({ id }) => id === 'push')!.group).toEqual(['Synthesis', 'Test bank', 'Responses']);
  expect(groupAt(moved.groups, ['Synthesis', 'Test bank', 'Responses'])).toMatchObject({ hidden: true });
  expect(groupAt(moved.groups, ['Synthesis', 'Test bank'])).toMatchObject({ hidden: true });

  const sibling = [...steps, step('other', ['Hold pilot', 'Other'])];
  const withSibling = mapGroups(sibling, [{ name: 'Hold pilot', groups: [{ name: 'Other', hidden: true }, { name: 'Test bank' }] }]);
  const joined = applied(sibling, renamedGroup(withSibling, sibling, bank, 'Other'));
  const other = groupAt(joined.groups, ['Hold pilot', 'Other'])!;
  expect(other).toMatchObject({ hidden: true });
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
  const scene = mapScene(layoutPipelineMap({ steps: drawn, edges: [] }), mapGroups(steps));
  expect(scene.collapsed.map(({ path, allSteps }) => [path, allSteps.map(({ id }) => id)])).toEqual([[bank, ['probe']]]);
  expect(scene.frames.map(({ path }) => path)).toEqual([pilot]);
});
