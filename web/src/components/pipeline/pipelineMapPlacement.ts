import type ELK from 'elkjs/lib/elk-api.js';
import type { ElkExtendedEdge as ElkEdge, ElkNode } from 'elkjs/lib/elk-api.js';
import { mapGroupId, type MapScene } from './mapGroups';
import { mapInputRows } from './mapInputRows';
import { mapAnchor, mapCardWidth, type MapEdge, type MapPoint } from './pipelineMapLayout';

/** A drawn card's size, and where each of its anchors sits within it. */
export interface MapCardFrame {
  readonly width: number;
  readonly height: number;
  /** By anchor id (`mapAnchor`). */
  readonly anchors: ReadonlyMap<string, MapPoint>;
}

export interface MapBox extends MapPoint {
  readonly width: number;
  readonly height: number;
}

/**
 * Where the cards sit: each card's top-left corner, a collapsed group's card among them; each expanded group's frame
 * (`mapGroupId`); and the extent with padding.
 */
export interface MapPlacement {
  readonly cards: ReadonlyMap<string, MapPoint>;
  readonly frames: ReadonlyMap<string, MapBox>;
  readonly width: number;
  readonly height: number;
}

export const mapPadding = 16;
/** The space above a group's cards inside its frame, where its title is drawn at natural scale. */
export const mapFrameTitle = 28;

const layoutOptions = {
  'elk.algorithm': 'layered',
  'elk.direction': 'RIGHT',
  'elk.padding': `[top=${mapPadding},left=${mapPadding},bottom=${mapPadding},right=${mapPadding}]`,
  'elk.layered.layering.strategy': 'NETWORK_SIMPLEX',
  'elk.layered.nodePlacement.strategy': 'BRANDES_KOEPF',
  'elk.layered.considerModelOrder.strategy': 'NODES_AND_EDGES',
  'elk.layered.considerModelOrder.components': 'MODEL_ORDER',
  'elk.separateConnectedComponents': 'true',
  'elk.spacing.componentComponent': '56',
  'elk.spacing.nodeNode': '12',
  'elk.layered.spacing.nodeNodeBetweenLayers': '48',
  // The map draws its own curves. Unlike polyline routing, spline routing does not widen a gap between columns for
  // steeper edges, so a card that grows taller moves no column.
  'elk.edgeRouting': 'SPLINES',
  'elk.hierarchyHandling': 'INCLUDE_CHILDREN',
};

const frameOptions = {
  'elk.padding': `[top=${mapFrameTitle + mapPadding / 2},left=${mapPadding},bottom=${mapPadding},right=${mapPadding}]`,
};

/** The anchor at which an edge ends on its reader: its input's row when the card draws one, else the card's own. */
function readerAnchor({ to, row }: MapEdge, frame: MapCardFrame | undefined) {
  const anchor = row === null ? undefined : mapAnchor(to, 'in', row);
  return anchor && frame?.anchors.has(anchor) ? anchor : mapAnchor(to, 'in');
}

/** A card's frame before it is measured. */
export const unmeasuredFrame: MapCardFrame = { width: mapCardWidth, height: 96, anchors: new Map() };

type Sizes = ReadonlyMap<string, { readonly width: number; readonly height: number }>;
export type MapPlacementInput = Pick<MapScene, 'order' | 'edges'>;
type SceneGroup = Extract<MapScene['order'][number], { kind: 'group' }>['group'];

/**
 * The expanded groups laid out on their own and placed as one box: those that no edge leaves and comes back to, so
 * that the box's place among the other cards keeps every edge pointing forward.
 */
function packedGroups(scene: MapPlacementInput): ReadonlyMap<string, SceneGroup> {
  const box = new Map<string, string>();
  const expanded = new Map<string, SceneGroup>();
  for (const item of scene.order) {
    if (item.kind !== 'group' || item.group.collapsed) continue;
    const id = mapGroupId(item.group.name);
    expanded.set(id, item.group);
    for (const step of item.group.steps) box.set(step.id, id);
  }
  const next = new Map<string, Set<string>>();
  for (const { from, to } of scene.edges) {
    const a = box.get(from) ?? from, b = box.get(to) ?? to;
    if (a !== b) (next.get(a) ?? next.set(a, new Set()).get(a)!).add(b);
  }
  const returns = (id: string) => {
    const seen = new Set<string>();
    const stack = [...next.get(id) ?? []];
    while (stack.length) {
      const at = stack.pop()!;
      if (at === id) return true;
      if (seen.has(at)) continue;
      seen.add(at);
      stack.push(...next.get(at) ?? []);
    }
    return false;
  };
  return new Map([...expanded].filter(([id]) => !returns(id)));
}

function cardNode(id: string, rows: readonly string[], sizes: Sizes): ElkNode {
  const { width, height } = sizes.get(id) ?? unmeasuredFrame;
  // Ports are ordered clockwise from the top left, so the west side's run from the bottom up.
  const west = [mapAnchor(id, 'in'), ...rows.map((row) => mapAnchor(id, 'in', row))].reverse();
  return {
    id,
    width: Math.round(width),
    height: Math.round(height),
    layoutOptions: { 'elk.portConstraints': 'FIXED_ORDER', 'elk.alignment': 'LEFT' },
    ports: [
      { id: mapAnchor(id, 'out'), layoutOptions: { 'elk.port.side': 'EAST', 'elk.port.index': '0' } },
      ...west.map((port, index) => ({ id: port, layoutOptions: { 'elk.port.side': 'WEST', 'elk.port.index': String(index + 1) } })),
    ],
  };
}

const stepNode = (step: MapScene['steps'][number], sizes: Sizes) => cardNode(step.id, mapInputRows(step).map(({ id }) => id), sizes);

const edgeNode = ({ id, from, to, row }: MapScene['edges'][number]): ElkEdge => ({
  id, sources: [mapAnchor(from, 'out')], targets: [mapAnchor(to, 'in', row ?? undefined)],
});

/**
 * A packed group's own layout: its cards and the edges between them, its unconnected parts packed into rows rather
 * than stacked in one column.
 */
function packedGroupGraph(id: string, group: SceneGroup, scene: MapPlacementInput, sizes: Sizes): ElkNode {
  const members = new Set(group.steps.map((step) => step.id));
  return {
    id,
    // Components are packed into rows to the aspect ratio only in a graph laid out on its own.
    layoutOptions: { ...layoutOptions, ...frameOptions, 'elk.hierarchyHandling': 'SEPARATE_CHILDREN', 'elk.aspectRatio': '2', 'elk.spacing.componentComponent': '24' },
    children: group.steps.map((step) => stepNode(step, sizes)),
    edges: scene.edges.filter(({ from, to }) => members.has(from) && members.has(to)).map(edgeNode),
  };
}

/**
 * The layout's input: one node per card in the author's order, an expanded group's cards inside a node of their own,
 * and one edge per map edge from its source's output port to its reader's input port. A card's ports are its output,
 * its own input and one per input row, in a fixed order whether or not the card draws the rows, so that a card's
 * density changes the space it takes and not the order of the cards. A packed group is one node of its laid-out size
 * (`packed`), which the edges to and from its cards end at.
 */
export function mapElkGraph(scene: MapPlacementInput, sizes: Sizes, packed: Sizes = new Map()): ElkNode {
  const box = new Map<string, string>();
  for (const item of scene.order) {
    if (item.kind !== 'group' || !packed.has(mapGroupId(item.group.name))) continue;
    for (const step of item.group.steps) box.set(step.id, mapGroupId(item.group.name));
  }
  return {
    id: 'map',
    layoutOptions,
    children: scene.order.map((item) => {
      if (item.kind === 'step') return stepNode(item.step, sizes);
      const id = mapGroupId(item.group.name);
      if (packed.has(id) || item.group.collapsed) return cardNode(id, [], packed.has(id) ? packed : sizes);
      return { id, layoutOptions: frameOptions, children: item.group.steps.map((step) => stepNode(step, sizes)) };
    }),
    edges: scene.edges.flatMap((edge) => {
      const from = box.get(edge.from) ?? edge.from, to = box.get(edge.to) ?? edge.to;
      if (from === to && box.has(edge.from)) return [];
      return [edgeNode(to === edge.to ? { ...edge, from } : { ...edge, from, to, row: null })];
    }),
  };
}

function readPlacement(result: ElkNode, packed: ReadonlyMap<string, ElkNode>): MapPlacement {
  const cards = new Map<string, MapPoint>();
  const frames = new Map<string, MapBox>();
  for (const { id, x = 0, y = 0, width = 0, height = 0, children } of result.children ?? []) {
    const inner = children ?? packed.get(id)?.children;
    if (!inner) {
      cards.set(id, { x, y });
      continue;
    }
    frames.set(id, { x, y, width, height });
    for (const child of inner) cards.set(child.id, { x: x + (child.x ?? 0), y: y + (child.y ?? 0) });
  }
  return { cards, frames, width: result.width ?? 0, height: result.height ?? 0 };
}

type Layouter = Pick<InstanceType<typeof ELK>, 'layout'>;

/** Places cards with an ELK instance, remembering recent placements by their input. */
export function mapPlacer(elk: () => Layouter, remembered = 32) {
  const placements = new Map<string, Promise<MapPlacement>>();
  return (scene: MapPlacementInput, sizes: Sizes) => {
    const groups = [...packedGroups(scene)].map(([id, group]) => packedGroupGraph(id, group, scene, sizes));
    const key = JSON.stringify([groups, mapElkGraph(scene, sizes, new Map(groups.map(({ id }) => [id, { width: 0, height: 0 }])))]);
    const known = placements.get(key);
    if (known) {
      placements.delete(key);
      placements.set(key, known);
      return known;
    }
    const placement = Promise.all(groups.map((group) => elk().layout(group))).then(async (laid) => {
      const packed = new Map(laid.map((group) => [group.id, group]));
      const graph = mapElkGraph(scene, sizes, new Map(laid.map(({ id, width = 0, height = 0 }) => [id, { width, height }])));
      return readPlacement(await elk().layout(graph), packed);
    });
    placements.set(key, placement);
    if (placements.size > remembered) placements.delete(placements.keys().next().value!);
    return placement;
  };
}

/** Where an edge starts, at its source's output anchor, and ends, at its reader's anchor. */
export function mapEdgeEnds(
  edge: MapEdge, cards: ReadonlyMap<string, MapPoint>, frames: ReadonlyMap<string, MapCardFrame>,
): { readonly a: MapPoint; readonly b: MapPoint } | undefined {
  const at = (stepId: string, anchor: string) => {
    const card = cards.get(stepId);
    const offset = frames.get(stepId)?.anchors.get(anchor);
    return card && offset ? { x: card.x + offset.x, y: card.y + offset.y } : undefined;
  };
  const a = at(edge.from, mapAnchor(edge.from, 'out'));
  const b = at(edge.to, readerAnchor(edge, frames.get(edge.to)));
  return a && b ? { a, b } : undefined;
}

/** The path of an edge from its source's output anchor to its reader's anchor. */
export function mapEdgePath(
  edge: MapEdge, cards: ReadonlyMap<string, MapPoint>, frames: ReadonlyMap<string, MapCardFrame>,
): string | undefined {
  const ends = mapEdgeEnds(edge, cards, frames);
  if (!ends) return undefined;
  const { a, b } = ends;
  const bend = Math.max(16, (b.x - a.x) / 2);
  return `M ${a.x} ${a.y} C ${a.x + bend} ${a.y}, ${b.x - bend} ${b.y}, ${b.x} ${b.y}`;
}

/** Card positions part of the way from one placement to the next; a card in only one is at its place there. */
export function betweenPlacements(
  from: ReadonlyMap<string, MapPoint>, to: ReadonlyMap<string, MapPoint>, t: number,
): ReadonlyMap<string, MapPoint> {
  return new Map([...to].map(([id, end]) => {
    const start = from.get(id);
    return [id, start ? { x: start.x + (end.x - start.x) * t, y: start.y + (end.y - start.y) * t } : end];
  }));
}

/** The least scale at which Fit draws the map: there a card's name, set at 12px, is drawn at 9px. */
export const mapLegibleZoom = 0.75;
