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
type SceneItem = MapScene['order'][number];
type SceneGroupItem = Extract<SceneItem, { kind: 'group' }>;

const itemId = (item: SceneItem) => item.kind === 'step' ? item.step.id : mapGroupId(item.group.path);
const expanded = (item: SceneItem): item is SceneGroupItem => item.kind === 'group' && !item.group.collapsed;

/** The cards an item draws: its own, or every card drawn inside its frame. */
function itemCards(item: SceneItem): string[] {
  return expanded(item) ? item.items.flatMap(itemCards) : [itemId(item)];
}

/** The strongly connected components' sizes, by node: Tarjan's algorithm over `next`. */
function componentSizes(nodes: readonly string[], next: ReadonlyMap<string, ReadonlySet<string>>) {
  const index = new Map<string, number>();
  const low = new Map<string, number>();
  const stack: string[] = [];
  const on = new Set<string>();
  const size = new Map<string, number>();
  const visit = (node: string) => {
    index.set(node, index.size);
    low.set(node, index.get(node)!);
    stack.push(node);
    on.add(node);
    for (const to of next.get(node) ?? []) {
      if (!index.has(to)) {
        visit(to);
        low.set(node, Math.min(low.get(node)!, low.get(to)!));
      } else if (on.has(to)) low.set(node, Math.min(low.get(node)!, index.get(to)!));
    }
    if (low.get(node) !== index.get(node)) return;
    const members: string[] = [];
    let member: string;
    do {
      member = stack.pop()!;
      on.delete(member);
      members.push(member);
    } while (member !== node);
    for (const each of members) size.set(each, members.length);
  };
  for (const node of nodes) if (!index.has(node)) visit(node);
  return size;
}

/**
 * The expanded groups laid out on their own and placed as one box: within a run (the map, or a packed group), each
 * expanded child group is contracted to one node, and one alone in its strongly connected component is packed, so that
 * the box's place among the other cards keeps every edge pointing forward. A group on a cycle stays a frame in the run,
 * and the same test is applied to its own child groups, every card outside it keeping the node it had.
 */
function packedGroups(scene: MapPlacementInput): ReadonlySet<string> {
  const packed = new Set<string>();
  const refine = (items: readonly SceneItem[], node: Map<string, string>) => {
    const groups = items.filter(expanded);
    if (!groups.length) return;
    const refined = new Map(node);
    for (const item of items) {
      const id = itemId(item);
      for (const card of itemCards(item)) refined.set(card, id);
    }
    const next = new Map<string, Set<string>>();
    for (const { from, to } of scene.edges) {
      const a = refined.get(from), b = refined.get(to);
      if (a !== undefined && b !== undefined && a !== b) (next.get(a) ?? next.set(a, new Set()).get(a)!).add(b);
    }
    const sizes = componentSizes([...new Set(refined.values())], next);
    for (const group of groups) {
      const id = mapGroupId(group.group.path);
      if (sizes.get(id) === 1) {
        packed.add(id);
        refine(group.items, new Map(group.items.flatMap(itemCards).map((card) => [card, card])));
      } else refine(group.items, refined);
    }
  };
  refine(scene.order, new Map(scene.order.flatMap(itemCards).map((card) => [card, card])));
  return packed;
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

const edgeNode = ({ id, from, to, row }: MapScene['edges'][number]): ElkEdge => ({
  id, sources: [mapAnchor(from, 'out')], targets: [mapAnchor(to, 'in', row ?? undefined)],
});

/**
 * One run's layout input: a node per item in the author's order, an expanded group's items inside a node of their own,
 * and one edge per map edge between two of the run's cards, from its source's output port to its reader's input port.
 * A card's ports are its output, its own input and one per input row, in a fixed order whether or not the card draws
 * the rows, so that a card's density changes the space it takes and not the order of the cards. A packed group is one
 * node of its laid-out size (`boxes`), which the edges to and from its cards end at.
 */
function runGraph(
  id: string, items: readonly SceneItem[], edges: MapScene['edges'], sizes: Sizes, packed: ReadonlySet<string>, boxes: Sizes,
  options: Record<string, string>,
): ElkNode {
  const box = new Map<string, string>();
  const inside = new Set<string>();
  let compound = false;
  const node = (item: SceneItem): ElkNode => {
    const itemKey = itemId(item);
    if (item.kind === 'step') {
      inside.add(itemKey);
      return cardNode(itemKey, mapInputRows(item.step).map((row) => row.id), sizes);
    }
    if (packed.has(itemKey)) {
      inside.add(itemKey);
      for (const card of itemCards(item)) box.set(card, itemKey);
      return cardNode(itemKey, [], boxes);
    }
    if (item.group.collapsed) {
      inside.add(itemKey);
      return cardNode(itemKey, [], sizes);
    }
    compound = true;
    return { id: itemKey, layoutOptions: frameOptions, children: item.items.map(node) };
  };
  const children = items.map(node);
  for (const [card] of box) inside.add(card);
  return {
    id,
    layoutOptions: compound ? { ...options, 'elk.hierarchyHandling': 'INCLUDE_CHILDREN' } : options,
    children,
    edges: edges.flatMap((edge) => {
      if (!inside.has(edge.from) || !inside.has(edge.to)) return [];
      const from = box.get(edge.from) ?? edge.from, to = box.get(edge.to) ?? edge.to;
      if (from === to && box.has(edge.from)) return [];
      return [edgeNode(to === edge.to ? { ...edge, from } : { ...edge, from, to, row: null })];
    }),
  };
}

/** A packed group's own layout options: its unconnected parts packed into rows rather than stacked in one column. */
const packedOptions = {
  // Components are packed into rows to the aspect ratio only in a graph laid out on its own.
  ...layoutOptions, ...frameOptions, 'elk.hierarchyHandling': 'SEPARATE_CHILDREN', 'elk.aspectRatio': '2', 'elk.spacing.componentComponent': '24',
};

/** The map's layout input with each packed group a box of the size given; the map's root run. */
export function mapElkGraph(scene: MapPlacementInput, sizes: Sizes, boxes: Sizes = new Map()): ElkNode {
  return runGraph('map', scene.order, scene.edges, sizes, new Set(boxes.keys()), boxes, layoutOptions);
}

/** Every card's and frame's place, from the root run's result and each packed run's, offset by where its box lies. */
function readPlacement(result: ElkNode, runs: ReadonlyMap<string, ElkNode>): MapPlacement {
  const cards = new Map<string, MapPoint>();
  const frames = new Map<string, MapBox>();
  const read = (nodes: readonly ElkNode[], left: number, top: number) => {
    for (const { id, x = 0, y = 0, width = 0, height = 0, children } of nodes) {
      const at = { x: left + x, y: top + y };
      const inner = children?.length ? children : runs.get(id)?.children;
      if (!inner) {
        cards.set(id, at);
        continue;
      }
      frames.set(id, { ...at, width, height });
      read(inner, at.x, at.y);
    }
  };
  read(result.children ?? [], 0, 0);
  return { cards, frames, width: result.width ?? 0, height: result.height ?? 0 };
}

type Layouter = Pick<InstanceType<typeof ELK>, 'layout'>;

/**
 * Places cards with an ELK instance. Each run (the map, or a packed group) is one layout, made after the packed groups
 * inside it and remembered by its own input, so that a change inside one packed group lays out again only the runs
 * that hold it.
 */
export function mapPlacer(elk: () => Layouter, remembered = 64) {
  const laid = new Map<string, Promise<ElkNode>>();
  const layout = (graph: ElkNode) => {
    const key = JSON.stringify(graph);
    let known = laid.get(key);
    if (known) laid.delete(key);
    else known = elk().layout(graph);
    laid.set(key, known);
    if (laid.size > remembered) laid.delete(laid.keys().next().value!);
    return known;
  };
  return async (scene: MapPlacementInput, sizes: Sizes): Promise<MapPlacement> => {
    const packed = packedGroups(scene);
    const runs = new Map<string, ElkNode>();
    const run = async (id: string, items: readonly SceneItem[], options: Record<string, string>): Promise<ElkNode> => {
      const inner = items.flatMap(function packedWithin(item): SceneGroupItem[] {
        if (!expanded(item)) return [];
        return packed.has(mapGroupId(item.group.path)) ? [item] : item.items.flatMap(packedWithin);
      });
      const done = await Promise.all(inner.map((item) => run(mapGroupId(item.group.path), item.items, packedOptions)));
      for (const result of done) runs.set(result.id, result);
      const boxes = new Map(done.map(({ id: box, width = 0, height = 0 }) => [box, { width, height }]));
      return layout(runGraph(id, items, scene.edges, sizes, packed, boxes, options));
    };
    return readPlacement(await run('map', scene.order, layoutOptions), runs);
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
