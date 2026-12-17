import type { GroupPresentation } from '@/generated/studioContracts';
import type { PlanStepView } from '@/features/pipeline/planView';
import type { MapEdge, MapLayout } from './pipelineMapLayout';

/** A group's place: its ancestors' names and its own, outermost first. Empty for the top level. */
export type GroupPath = readonly string[];

const pathSeparator = ' / ';

/** A group named outside its frame or heading: its path, joined ("Hold pilot / Test bank"). Never parsed. */
export function groupText(path: GroupPath) {
  return path.join(pathSeparator);
}

/** A step named outside its group's frame: its group's path and its label ("Hold pilot / Test bank / Responses"). */
export function stepText(path: GroupPath | undefined, label: string) {
  return [...path ?? [], label].join(pathSeparator);
}

/** A step named outside its group's frame, by `stepText`; a step in no group is named by its label. */
export function stepName(step: { readonly label: string; readonly group?: GroupPath }) {
  return stepText(step.group, step.label);
}

export function samePath(a: GroupPath, b: GroupPath) {
  return a.length === b.length && a.every((name, index) => name === b[index]);
}

/** Whether `path` is `ancestor` or lies beneath it. */
export function pathWithin(path: GroupPath, ancestor: GroupPath) {
  return ancestor.length <= path.length && ancestor.every((name, index) => name === path[index]);
}

/** A group of steps as the map shows it. */
export interface MapGroup<Step extends GroupedStep = PlanStepView> {
  readonly name: string;
  readonly path: GroupPath;
  /** The steps directly in it, in the order they were given. */
  readonly steps: readonly Step[];
  /** Every step beneath it, its child groups' included, in the order they were given. */
  readonly allSteps: readonly Step[];
  /** Its child groups, in the author's order. */
  readonly groups: readonly MapGroup<Step>[];
  /** Whether the map draws it as one card, by `groupOpen`. */
  readonly collapsed: boolean;
  readonly hidden: boolean;
}

/**
 * The groups a window opened or closed against the default, each by its `groupKey`: true for open, false for closed.
 * The window keeps it in Studio's own folder; the project never stores it.
 */
export type OpenedGroups = Readonly<Record<string, boolean>>;

export const groupKey = (path: GroupPath) => JSON.stringify(path);

/** Whether the group at `path` is open: a group inside another is closed until opened, an outer group open until closed. */
export function groupOpen(opened: OpenedGroups, path: GroupPath) {
  return opened[groupKey(path)] ?? path.length === 1;
}

/** `opened` with each group of `changes` opened or closed, holding only groups of `groups` whose state is not the default. */
export function withGroupsOpen(
  groups: readonly MapGroup<GroupedStep>[], opened: OpenedGroups, changes: Iterable<readonly [GroupPath, boolean]>,
): OpenedGroups {
  const state = new Map(Object.entries(opened));
  for (const [path, open] of changes) state.set(groupKey(path), open);
  const result: Record<string, boolean> = {};
  for (const { path } of everyGroup(groups)) {
    const key = groupKey(path);
    const open = state.get(key);
    if (open !== undefined && open !== (path.length === 1)) result[key] = open;
  }
  return result;
}

/** Close Other Groups: the group at `path` and every group holding it open, every other group closed. */
export function closedOtherGroups(groups: readonly MapGroup<GroupedStep>[], opened: OpenedGroups, path: GroupPath): OpenedGroups {
  return withGroupsOpen(groups, opened, everyGroup(groups).map((group) => [group.path, pathWithin(path, group.path)] as const));
}

type GroupedStep = Pick<PlanStepView, 'id' | 'group'>;

/** The state a group is shown in, and its child groups': what the presentation stores. */
export interface ShownGroup {
  readonly name: string;
  readonly hidden: boolean;
  readonly groups: readonly ShownGroup[];
}

interface Branch<Step> {
  readonly path: GroupPath;
  readonly steps: Step[];
  readonly all: Step[];
  /** In the order of their first step. */
  readonly children: Map<string, Branch<Step>>;
}

/** The groups the steps' paths pass through, as a tree. */
function branches<Step extends GroupedStep>(steps: readonly Step[]): Branch<Step> {
  const root: Branch<Step> = { path: [], steps: [], all: [], children: new Map() };
  for (const step of steps) {
    let at = root;
    for (const name of step.group ?? []) {
      let next = at.children.get(name);
      if (!next) at.children.set(name, next = { path: [...at.path, name], steps: [], all: [], children: new Map() });
      next.all.push(step);
      at = next;
    }
    if (at !== root) at.steps.push(step);
  }
  return root;
}

/** The siblings' order: those the presentation lists, in its order, then the others in the order of their first step. */
function siblingOrder(children: ReadonlyMap<string, unknown>, stored: readonly { readonly name: string }[]) {
  const listed = new Set(stored.map(({ name }) => name));
  return [...stored.map(({ name }) => name).filter((name) => children.has(name)), ...[...children.keys()].filter((name) => !listed.has(name))];
}

/**
 * The project's top-level groups, each holding its child groups, in the author's order: at each level those the
 * presentation lists, in its order, then the others in the order of their first step. A listed group that no step is
 * in is not shown. Each is open or closed by `opened`.
 */
export function mapGroups<Step extends GroupedStep>(
  steps: readonly Step[], stored: readonly GroupPresentation[] = [], opened: OpenedGroups = {},
): MapGroup<Step>[] {
  const level = (children: ReadonlyMap<string, Branch<Step>>, entries: readonly GroupPresentation[]): MapGroup<Step>[] => {
    const listed = new Map(entries.map((entry) => [entry.name, entry]));
    return siblingOrder(children, entries).map((name) => {
      const branch = children.get(name)!;
      const entry = listed.get(name);
      return {
        name, path: branch.path, steps: branch.steps, allSteps: branch.all, groups: level(branch.children, entry?.groups ?? []),
        collapsed: !groupOpen(opened, branch.path), hidden: !!entry?.hidden,
      };
    });
  };
  return level(branches(steps).children, stored);
}

/** Every group of the tree, each before its child groups. */
export function everyGroup<Group extends { readonly groups: readonly Group[] }>(groups: readonly Group[]): Group[] {
  return groups.flatMap((group) => [group, ...everyGroup(group.groups)]);
}

/** The group at `path`, if any. */
export function groupAt<Group extends { readonly name: string; readonly groups: readonly Group[] }>(groups: readonly Group[], path: GroupPath): Group | undefined {
  let found: Group | undefined;
  let siblings = groups;
  for (const name of path) {
    found = siblings.find((group) => group.name === name);
    if (!found) return undefined;
    siblings = found.groups;
  }
  return found;
}

/**
 * The presentation's tree for groups shown in this order and state: at each level the shortest list that `mapGroups`
 * reads back as them, so that a group with no state of its own, in its unlisted order and with no written descendant,
 * is not written. A group no step is in is not written.
 */
export function storedGroups(groups: readonly ShownGroup[], steps: readonly GroupedStep[]) {
  const level = (shown: readonly ShownGroup[], children: ReadonlyMap<string, Branch<GroupedStep>>): GroupPresentation[] => {
    const present = shown.filter(({ name }) => children.has(name));
    const written = present.map(({ name, hidden, groups: inner }): GroupPresentation => {
      const stored = level(inner, children.get(name)!.children);
      return { name, ...hidden && { hidden: true }, ...stored.length && { groups: stored } };
    });
    const unlisted = [...children.keys()];
    const plain = (entry: GroupPresentation) => !entry.hidden && !entry.groups;
    let start = written.length;
    while (start > 0 && plain(written[start - 1])) {
      const rest = present.slice(start - 1).map(({ name }) => name);
      const own = unlisted.filter((name) => rest.includes(name));
      if (own.some((name, index) => name !== rest[index])) break;
      start -= 1;
    }
    return written.slice(0, start);
  };
  return level(groups, branches(steps).children);
}

/** The tree with the siblings at `parent` replaced. */
function withSiblings(groups: readonly ShownGroup[], parent: GroupPath, change: (siblings: readonly ShownGroup[]) => readonly ShownGroup[]): readonly ShownGroup[] {
  if (!parent.length) return change(groups);
  const [name, ...rest] = parent;
  return groups.map((group) => group.name === name ? { ...group, groups: withSiblings(group.groups, rest, change) } : group);
}

/**
 * `added` put among `siblings` at `at`: one with a sibling's name joins it, recursively, and the sibling keeps its place
 * and state; the others go in at `at`, in their order.
 */
function joined(siblings: readonly ShownGroup[], added: readonly ShownGroup[], at = siblings.length): ShownGroup[] {
  const result = [...siblings];
  const inserted: ShownGroup[] = [];
  for (const group of added) {
    const index = result.findIndex(({ name }) => name === group.name);
    if (index < 0) inserted.push(group);
    else result[index] = { ...result[index], groups: joined(result[index].groups, group.groups) };
  }
  result.splice(at, 0, ...inserted);
  return result;
}

/** Each step's path after `change`, for the steps it changes. */
export function movedSteps<Step extends GroupedStep>(steps: readonly Step[], change: (path: GroupPath) => GroupPath | undefined) {
  const moved = new Map<string, GroupPath>();
  for (const step of steps) {
    const path = change(step.group ?? []);
    if (path && !samePath(path, step.group ?? [])) moved.set(step.id, path);
  }
  return moved;
}

function withPaths<Step extends GroupedStep>(steps: readonly Step[], paths: ReadonlyMap<string, GroupPath>) {
  return steps.map((step) => paths.has(step.id) ? { ...step, group: [...paths.get(step.id)!] } : step);
}

/** The presentation's tree after a change to one group's stored state. */
export function changedGroup(
  groups: readonly MapGroup<GroupedStep>[], steps: readonly GroupedStep[], path: GroupPath,
  change: Partial<Pick<ShownGroup, 'hidden'>>,
) {
  const name = path[path.length - 1];
  return storedGroups(withSiblings(groups, path.slice(0, -1), (siblings) =>
    siblings.map((group) => group.name === name ? { ...group, ...change } : group)), steps);
}

/** The presentation's tree with one group moved one place earlier or later among its siblings, or undefined where it cannot move. */
export function movedGroup(groups: readonly MapGroup<GroupedStep>[], steps: readonly GroupedStep[], path: GroupPath, by: -1 | 1) {
  const siblings = path.length > 1 ? groupAt(groups, path.slice(0, -1))?.groups ?? [] : groups;
  const from = siblings.findIndex(({ name }) => name === path[path.length - 1]);
  const to = from + by;
  if (from < 0 || to < 0 || to >= siblings.length) return undefined;
  return storedGroups(withSiblings(groups, path.slice(0, -1), (order) => {
    const swapped = [...order];
    [swapped[from], swapped[to]] = [swapped[to], swapped[from]];
    return swapped;
  }), steps);
}

/** A change to the steps' paths and the presentation's tree, as one edit. */
export interface Regrouping {
  readonly steps: ReadonlyMap<string, GroupPath>;
  readonly groups: readonly GroupPresentation[];
}

/**
 * A group renamed: its name replaced in the path of every step beneath it. Renamed to a sibling's name, the two join,
 * recursively, and the sibling keeps its place and state.
 */
export function renamedGroup(groups: readonly MapGroup<GroupedStep>[], steps: readonly GroupedStep[], path: GroupPath, to: string): Regrouping {
  const depth = path.length - 1;
  const paths = movedSteps(steps, (at) => pathWithin(at, path) ? [...at.slice(0, depth), to, ...at.slice(depth + 1)] : undefined);
  const tree = withSiblings(groups, path.slice(0, -1), (siblings) => {
    const moving = siblings.find(({ name }) => name === path[depth]);
    if (!moving) return siblings;
    const others = siblings.filter((group) => group !== moving);
    const at = siblings.indexOf(moving);
    return others.some(({ name }) => name === to) ? joined(others, [{ ...moving, name: to }], at)
      : siblings.map((group) => group === moving ? { ...group, name: to } : group);
  });
  return { steps: paths, groups: storedGroups(tree, withPaths(steps, paths)) };
}

/**
 * A group moved, with everything beneath it, into another group or to the top level (`into` empty). Where the
 * destination holds a group of its name, the two join and that group keeps its place and state.
 */
export function movedInto(groups: readonly MapGroup<GroupedStep>[], steps: readonly GroupedStep[], path: GroupPath, into: GroupPath): Regrouping {
  const name = path[path.length - 1];
  const paths = movedSteps(steps, (at) => pathWithin(at, path) ? [...into, name, ...at.slice(path.length)] : undefined);
  const moving = groupAt(groups, path);
  const removed = withSiblings(groups, path.slice(0, -1), (siblings) => siblings.filter((group) => group.name !== name));
  const tree = moving ? withSiblings(removed, into, (siblings) => joined(siblings, [moving])) : removed;
  return { steps: paths, groups: storedGroups(tree, withPaths(steps, paths)) };
}

/** A group dissolved: its steps and child groups move into the group that holds it, at its place. */
export function dissolvedGroup(groups: readonly MapGroup<GroupedStep>[], steps: readonly GroupedStep[], path: GroupPath): Regrouping {
  const depth = path.length - 1;
  const paths = movedSteps(steps, (at) => pathWithin(at, path) ? [...at.slice(0, depth), ...at.slice(depth + 1)] : undefined);
  const tree = withSiblings(groups, path.slice(0, -1), (siblings) => {
    const at = siblings.findIndex(({ name }) => name === path[depth]);
    if (at < 0) return siblings;
    return joined(siblings.filter((_, index) => index !== at), siblings[at].groups, at);
  });
  return { steps: paths, groups: storedGroups(tree, withPaths(steps, paths)) };
}

/** Where a group can move: the top level and every group that is not it, not beneath it, and not where it already is. */
export function groupDestinations(groups: readonly MapGroup<GroupedStep>[], path: GroupPath): GroupPath[] {
  const parent = path.slice(0, -1);
  return [[], ...everyGroup(groups).map((group) => group.path)]
    .filter((into) => !pathWithin(into, path) && !samePath(into, parent));
}

/** The longest path all the steps' paths begin with: the deepest group that holds every one of them. */
export function sharedPath(steps: readonly GroupedStep[]): GroupPath {
  const [first, ...rest] = steps.map(({ group }) => group ?? []);
  if (!first) return [];
  let length = first.length;
  for (const path of rest) {
    let shared = 0;
    while (shared < length && shared < path.length && path[shared] === first[shared]) shared += 1;
    length = shared;
  }
  return first.slice(0, length);
}

const groupPrefix = 'group:';

/** The id of a collapsed group's card or an expanded group's frame; no step's key can take it. */
export function mapGroupId(path: GroupPath) {
  return groupPrefix + JSON.stringify(path);
}

/** Whether a card stands for several steps: a collapsed group's or a fold's. */
export function isMapGroupId(id: string) {
  return id.startsWith(groupPrefix);
}

/** Which side of an isolated step a fold's steps lie on. */
export type MapFoldReach = 'upstream' | 'downstream';

/**
 * Steps of an isolated step's lineage drawn as one card: those of one group, on one side of the step, that the
 * isolated map does not draw as cards of their own.
 */
export interface MapFold {
  readonly id: string;
  readonly path: GroupPath;
  readonly reach: MapFoldReach;
  readonly steps: readonly PlanStepView[];
}

/** A fold's id; neither a step's key nor a group's id can take it. */
export function mapFoldId(path: GroupPath, reach: MapFoldReach) {
  return groupPrefix + JSON.stringify({ [reach]: path });
}

/** An edge between two cards on the map, either of which may be a collapsed group: `count` edges between steps. */
export interface MapSceneEdge extends MapEdge {
  readonly count: number;
}

/**
 * One thing the map lays out: a step's card, or a group's frame or collapsed card. An expanded group's items are its
 * steps' cards then its child groups', each drawn; a collapsed group has none.
 */
export type MapSceneItem =
  | { readonly kind: 'step'; readonly step: PlanStepView }
  | { readonly kind: 'fold'; readonly fold: MapFold }
  | { readonly kind: 'group'; readonly group: MapGroup; readonly items: readonly MapSceneItem[] };

/**
 * What the map draws: the steps with no collapsed or hidden group on their path, in their layout order; each expanded
 * group with no collapsed or hidden ancestor as a frame around what is drawn of it; each collapsed group with none as
 * one card. A group holds only the steps the layout has, and one with none is not drawn. An edge is drawn between the
 * cards of its two ends, a step's card being its outermost collapsed group's: edges between the same two cards and
 * input row are merged, an edge whose ends have one card is not drawn, and an edge to or from a hidden step is not drawn.
 * A folded step is drawn as its fold's card, which sits in the deepest drawn group on the fold's path.
 */
export interface MapScene {
  readonly steps: readonly PlanStepView[];
  readonly frames: readonly MapGroup[];
  readonly collapsed: readonly MapGroup[];
  /** Each fold, with the path of the frame it sits in. */
  readonly folds: readonly { readonly fold: MapFold; readonly within: GroupPath }[];
  readonly edges: readonly MapSceneEdge[];
  /** The card a step is drawn as: its own, its collapsed group's or its fold's; none when it is hidden. */
  cardOf(stepId: string): string | undefined;
  /** The top level: ungrouped steps, then each drawn group, in the author's order. */
  readonly order: readonly MapSceneItem[];
}

/** The groups holding only the steps in `laid`, those holding none dropped. */
function laidGroups(groups: readonly MapGroup[], laid: ReadonlySet<string>): MapGroup[] {
  return groups.flatMap((group) => {
    const allSteps = group.allSteps.every(({ id }) => laid.has(id)) ? group.allSteps : group.allSteps.filter(({ id }) => laid.has(id));
    if (!allSteps.length) return [];
    if (allSteps === group.allSteps) return [group];
    return [{ ...group, allSteps, steps: group.steps.filter(({ id }) => laid.has(id)), groups: laidGroups(group.groups, laid) }];
  });
}

export function mapScene(
  layout: Pick<MapLayout, 'steps' | 'edges'>, allGroups: readonly MapGroup[], folds: readonly MapFold[] = [],
): MapScene {
  const cardOf = new Map<string, string | undefined>();
  for (const fold of folds) for (const { id } of fold.steps) cardOf.set(id, fold.id);
  const laid = new Set(layout.steps.flatMap(({ id }) => cardOf.has(id) ? [] : [id]));
  const groups = laidGroups(allGroups, laid);
  const framed = (each: readonly MapGroup[]): GroupPath[] => each.flatMap((group) =>
    group.hidden || group.collapsed ? [] : [group.path, ...framed(group.groups)]);
  const laidPaths = new Set(framed(groups).map(groupKey));
  const within = new Map<string, MapFold[]>();
  const placed: { fold: MapFold; within: GroupPath }[] = [];
  for (const fold of folds) {
    let depth = fold.path.length;
    while (depth > 0 && !laidPaths.has(groupKey(fold.path.slice(0, depth)))) depth -= 1;
    const path = fold.path.slice(0, depth);
    within.set(groupKey(path), [...within.get(groupKey(path)) ?? [], fold]);
    placed.push({ fold, within: path });
  }
  const foldItems = (path: GroupPath) => (within.get(groupKey(path)) ?? []).map((fold) => ({ kind: 'fold' as const, fold }));
  const items = (group: MapGroup): MapSceneItem[] => [
    ...group.steps.map((step) => ({ kind: 'step' as const, step })),
    ...foldItems(group.path),
    ...group.groups.flatMap(visit),
  ];
  function visit(group: MapGroup): MapSceneItem[] {
    if (group.hidden) {
      for (const { id } of group.allSteps) cardOf.set(id, undefined);
      return [];
    }
    if (group.collapsed) {
      const id = mapGroupId(group.path);
      for (const step of group.allSteps) cardOf.set(step.id, id);
      return [{ kind: 'group', group, items: [] }];
    }
    const drawn = items(group);
    if (!drawn.length) return [];
    return [{ kind: 'group', group, items: drawn }];
  }
  const grouped = groups.flatMap(visit);
  const drawnGroups = (each: readonly MapSceneItem[]): MapSceneItem[] => each.flatMap((item) => item.kind === 'group' ? [item, ...drawnGroups(item.items)] : []);
  const shown = drawnGroups(grouped).flatMap((item) => item.kind === 'group' ? [item.group] : []);
  const card = (stepId: string) => cardOf.has(stepId) ? cardOf.get(stepId) : stepId;
  const edges = new Map<string, MapSceneEdge>();
  for (const edge of layout.edges) {
    const from = card(edge.from);
    const to = card(edge.to);
    if (!from || !to || from === to) continue;
    if (from === edge.from && to === edge.to) {
      edges.set(edge.id, { ...edge, count: 1 });
      continue;
    }
    const row = to === edge.to ? edge.row : null;
    const id = JSON.stringify([from, to, row]);
    const merged = edges.get(id);
    edges.set(id, { id, from, to, inputId: null, row, count: (merged?.count ?? 0) + 1 });
  }
  const inGroup = new Set(groups.flatMap(({ allSteps }) => allSteps.map(({ id }) => id)));
  return {
    steps: layout.steps.filter(({ id }) => card(id) === id),
    frames: shown.filter(({ collapsed }) => !collapsed),
    collapsed: shown.filter(({ collapsed }) => collapsed),
    folds: placed,
    edges: [...edges.values()],
    cardOf: card,
    order: [
      ...layout.steps.filter(({ id }) => !inGroup.has(id) && card(id) === id).map((step) => ({ kind: 'step' as const, step })),
      ...foldItems([]), ...grouped,
    ],
  };
}
