import type { GroupPresentation } from '@/generated/studioContracts';
import type { PlanStepView } from '@/features/pipeline/planView';
import type { MapEdge, MapLayout } from './pipelineMapLayout';

/** A group of steps as the map shows it. */
export interface MapGroup {
  readonly name: string;
  /** Its steps, in the order they were given. */
  readonly steps: readonly PlanStepView[];
  readonly collapsed: boolean;
  readonly hidden: boolean;
}

type GroupedStep = Pick<PlanStepView, 'id' | 'group'>;

/**
 * The project's groups in the author's order: those the presentation lists, in its order, then the others in the order
 * of their first step. A listed group that no step is in is not shown.
 */
export function mapGroups<Step extends GroupedStep>(steps: readonly Step[], stored: readonly GroupPresentation[] = []) {
  const members = new Map<string, Step[]>();
  for (const step of steps) if (step.group) (members.get(step.group) ?? members.set(step.group, []).get(step.group)!).push(step);
  const listed = new Map(stored.map((entry) => [entry.name, entry]));
  const order = [...stored.map(({ name }) => name).filter((name) => members.has(name)),
    ...[...members.keys()].filter((name) => !listed.has(name))];
  return order.map((name) => ({
    name, steps: members.get(name)!, collapsed: !!listed.get(name)?.collapsed, hidden: !!listed.get(name)?.hidden,
  }));
}

/**
 * The presentation's list for groups shown in this order and state: the shortest one that `mapGroups` reads back as
 * them, so that groups in their unlisted order and state are not written.
 */
export function storedGroups(groups: readonly Pick<MapGroup, 'name' | 'collapsed' | 'hidden'>[], steps: readonly GroupedStep[]) {
  const unlisted = mapGroups(steps).map(({ name }) => name);
  const plain = (group: (typeof groups)[number]) => !group.collapsed && !group.hidden;
  let start = groups.length;
  while (start > 0 && plain(groups[start - 1])) {
    const rest = groups.slice(start - 1).map(({ name }) => name);
    const own = unlisted.filter((name) => rest.includes(name));
    if (own.some((name, index) => name !== rest[index])) break;
    start -= 1;
  }
  return groups.slice(0, start).map(({ name, collapsed, hidden }): GroupPresentation => ({
    name, ...collapsed && { collapsed: true }, ...hidden && { hidden: true },
  }));
}

/** The presentation's list after a change to one group's state. */
export function changedGroup(
  groups: readonly MapGroup[], steps: readonly GroupedStep[], name: string,
  change: Partial<Pick<MapGroup, 'collapsed' | 'hidden'>>,
) {
  return storedGroups(groups.map((group) => group.name === name ? { ...group, ...change } : group), steps);
}

/** The presentation's list with one group moved one place earlier or later, or undefined where it cannot move. */
export function movedGroup(groups: readonly MapGroup[], steps: readonly GroupedStep[], name: string, by: -1 | 1) {
  const from = groups.findIndex((group) => group.name === name);
  const to = from + by;
  if (from < 0 || to < 0 || to >= groups.length) return undefined;
  const order = [...groups];
  [order[from], order[to]] = [order[to], order[from]];
  return storedGroups(order, steps);
}

/**
 * The presentation's list after a group's steps take another name. Renamed to a group that exists, the steps join it
 * and it keeps its own place and state.
 */
export function renamedGroup(groups: readonly MapGroup[], steps: readonly GroupedStep[], from: string, to: string) {
  const joins = groups.some(({ name }) => name === to);
  const renamed = steps.map((step) => step.group === from ? { ...step, group: to } : step);
  return storedGroups(joins ? groups.filter(({ name }) => name !== from)
    : groups.map((group) => group.name === from ? { ...group, name: to } : group), renamed);
}

/** The id of a collapsed group's card or an expanded group's frame; no step's key can take it. */
export function mapGroupId(name: string) {
  return `group:${name}`;
}

export function isMapGroupId(id: string) {
  return id.startsWith('group:');
}

/** An edge between two cards on the map, either of which may be a collapsed group: `count` edges between steps. */
export interface MapSceneEdge extends MapEdge {
  readonly count: number;
}

/**
 * What the map draws: the steps outside collapsed or hidden groups, in their layout order; each expanded group as a
 * frame around its steps; each collapsed group as one card. A group holds only the steps the layout has, and one with
 * none is not drawn. An edge to or from a collapsed group's step is merged with the others between the same two
 * cards; an edge to or from a hidden step is not drawn.
 */
export interface MapScene {
  readonly steps: readonly PlanStepView[];
  readonly frames: readonly MapGroup[];
  readonly collapsed: readonly MapGroup[];
  readonly edges: readonly MapSceneEdge[];
  /** Ungrouped steps, then each group's frame or card, in the author's order. */
  readonly order: readonly ({ readonly kind: 'step'; readonly step: PlanStepView } | { readonly kind: 'group'; readonly group: MapGroup })[];
}

export function mapScene(layout: Pick<MapLayout, 'steps' | 'edges'>, allGroups: readonly MapGroup[]): MapScene {
  const laid = new Set(layout.steps.map(({ id }) => id));
  const groups = allGroups.map((group) => group.steps.every(({ id }) => laid.has(id)) ? group
    : { ...group, steps: group.steps.filter(({ id }) => laid.has(id)) }).filter(({ steps }) => steps.length);
  const owner = new Map<string, MapGroup>();
  for (const group of groups) for (const step of group.steps) owner.set(step.id, group);
  const card = (stepId: string) => {
    const group = owner.get(stepId);
    return group?.hidden ? undefined : group?.collapsed ? mapGroupId(group.name) : stepId;
  };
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
  const shown = groups.filter(({ hidden }) => !hidden);
  return {
    steps: layout.steps.filter(({ id }) => card(id) === id),
    frames: shown.filter(({ collapsed }) => !collapsed),
    collapsed: shown.filter(({ collapsed }) => collapsed),
    edges: [...edges.values()],
    order: [
      ...layout.steps.filter(({ id }) => !owner.has(id)).map((step) => ({ kind: 'step' as const, step })),
      ...shown.map((group) => ({ kind: 'group' as const, group })),
    ],
  };
}
