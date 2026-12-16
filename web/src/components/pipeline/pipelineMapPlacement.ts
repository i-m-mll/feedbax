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

/** How the map draws the wires between groups: one for each pair of groups, ending on their frames, or each by itself. */
export type MapWireStyle = 'group' | 'each';

/**
 * A wire as drawn: between two cards, or under the `group` style between a card or frame and another, standing for
 * `count` of the scene's edges. Its route is an orthogonal polyline from its source to its reader.
 */
export interface MapPlacedWire {
  readonly id: string;
  readonly from: string;
  readonly to: string;
  readonly row: string | null;
  readonly count: number;
  readonly points: readonly MapPoint[];
}

/**
 * Where the cards sit: each card's top-left corner, a collapsed group's card among them; each expanded group's frame
 * (`mapGroupId`); each drawn wire's route; and the extent with padding.
 */
export interface MapPlacement {
  readonly cards: ReadonlyMap<string, MapPoint>;
  readonly frames: ReadonlyMap<string, MapBox>;
  readonly wires: ReadonlyMap<string, MapPlacedWire>;
  readonly width: number;
  readonly height: number;
}

export const mapPadding = 16;
/** The space above a group's cards inside its frame, where its title is drawn at natural scale. */
export const mapFrameTitle = 28;

/** Crossing minimisation keeps each card's `elk.position`, its place in the author's order, where nothing else decides. */
const authorsOrder = { 'elk.layered.crossingMinimization.semiInteractive': 'true' };

const layoutOptions = {
  ...authorsOrder,
  'elk.algorithm': 'layered',
  'elk.direction': 'RIGHT',
  'elk.padding': `[top=${mapPadding},left=${mapPadding},bottom=${mapPadding},right=${mapPadding}]`,
  'elk.hierarchyHandling': 'INCLUDE_CHILDREN',
  'elk.edgeRouting': 'ORTHOGONAL',
  'elk.layered.considerModelOrder.strategy': 'NODES_AND_EDGES',
  'elk.layered.nodePlacement.strategy': 'NETWORK_SIMPLEX',
  'elk.spacing.nodeNode': '16',
  'elk.layered.spacing.nodeNodeBetweenLayers': '48',
  'elk.spacing.edgeNode': '12',
  'elk.spacing.edgeEdge': '8',
  'elk.layered.spacing.edgeNodeBetweenLayers': '12',
  'elk.layered.spacing.edgeEdgeBetweenLayers': '8',
  'elk.json.shapeCoords': 'ROOT',
  'elk.json.edgeCoords': 'ROOT',
};

// Read in each group's own graph as well as the map's, unlike the options above.
const frameOptions = {
  ...authorsOrder,
  'elk.padding': `[top=${mapFrameTitle + mapPadding / 2},left=${mapPadding},bottom=${mapPadding},right=${mapPadding}]`,
};

/** The anchor at which an edge ends on its reader: its input's row when the card draws one, else the card's own. */
function readerAnchor({ to, row }: MapEdge, frame: MapCardFrame | undefined) {
  const anchor = row === null ? undefined : mapAnchor(to, 'in', row);
  return anchor && frame?.anchors.has(anchor) ? anchor : mapAnchor(to, 'in');
}

/** A card's frame before it is measured. */
export const unmeasuredFrame: MapCardFrame = { width: mapCardWidth, height: 96, anchors: new Map() };

type Frames = ReadonlyMap<string, MapCardFrame>;
export type MapPlacementInput = Pick<MapScene, 'order' | 'edges'>;
type SceneItem = MapScene['order'][number];

const itemId = (item: SceneItem) => item.kind === 'step' ? item.step.id : mapGroupId(item.group.path);
const open = (item: SceneItem): item is Extract<SceneItem, { kind: 'group' }> => item.kind === 'group' && !item.group.collapsed;

type DrawnWire = Omit<MapPlacedWire, 'points'>;

/**
 * The wires drawn for the scene's edges. Under `each`, one per edge. Under `group`, an edge whose ends lie in different
 * open groups ends instead on the outermost frame that holds one end and not the other, and the edges so ending on the
 * same two things are one wire.
 */
export function mapWires(scene: MapPlacementInput, style: MapWireStyle): DrawnWire[] {
  const frames = new Map<string, readonly string[]>();
  const visit = (items: readonly SceneItem[], path: readonly string[]) => {
    for (const item of items) {
      frames.set(itemId(item), path);
      if (open(item)) visit(item.items, [...path, itemId(item)]);
    }
  };
  visit(scene.order, []);
  const wires = new Map<string, DrawnWire>();
  for (const { id, from, to, row, count } of scene.edges) {
    const a = frames.get(from), b = frames.get(to);
    if (style === 'each' || !a || !b) {
      wires.set(id, { id, from, to, row, count });
      continue;
    }
    let shared = 0;
    while (shared < a.length && shared < b.length && a[shared] === b[shared]) shared += 1;
    const source = a[shared] ?? from, reader = b[shared] ?? to;
    if (source === from && reader === to) {
      wires.set(id, { id, from, to, row, count });
      continue;
    }
    const key = JSON.stringify([source, reader]);
    const merged = wires.get(key);
    wires.set(key, { id: key, from: source, to: reader, row: null, count: (merged?.count ?? 0) + count });
  }
  return [...wires.values()];
}

/** A card's node: its output, its own input and one per input row as ports, at their drawn places once measured. */
function cardNode(id: string, rows: readonly string[], frames: Frames, order: number): ElkNode {
  const { width, height, anchors } = frames.get(id) ?? unmeasuredFrame;
  // Ports are ordered clockwise from the top left, so the west side's run from the bottom up.
  const west = [mapAnchor(id, 'in'), ...rows.map((row) => mapAnchor(id, 'in', row))].reverse();
  const ports = [mapAnchor(id, 'out'), ...west];
  const placed = ports.every((port) => anchors.has(port));
  return {
    id,
    width: Math.round(width),
    height: Math.round(height),
    layoutOptions: {
      'elk.portConstraints': placed ? 'FIXED_POS' : 'FIXED_ORDER',
      'elk.position': `(0,${order})`,
    },
    ports: ports.map((port, index) => ({
      id: port,
      width: 0,
      height: 0,
      ...placed && anchors.get(port),
      layoutOptions: { 'elk.port.side': index ? 'WEST' : 'EAST', 'elk.port.index': String(index) },
    })),
  };
}

/**
 * The map's layout input: a node per item in the author's order, an open group's items inside a node of their own,
 * and an edge per drawn wire, from its source's output port, or a frame, to its reader's input or row port, or a frame.
 * A card's ports are its output, its own input and one per input row whether or not the card draws the rows, so that a
 * card's density changes the space it takes and not the order of the cards.
 */
function mapElkGraph(scene: MapPlacementInput, frames: Frames, wires: readonly DrawnWire[]): ElkNode {
  let order = 0;
  const node = (item: SceneItem): ElkNode => {
    if (item.kind === 'step') return cardNode(item.step.id, mapInputRows(item.step).map((row) => row.id), frames, order++);
    const id = mapGroupId(item.group.path);
    if (item.group.collapsed) return cardNode(id, [], frames, order++);
    return { id, layoutOptions: frameOptions, children: item.items.map(node) };
  };
  const children = scene.order.map(node);
  const cards = new Set<string>();
  const collect = (nodes: readonly ElkNode[]) => {
    for (const each of nodes) each.children ? collect(each.children) : cards.add(each.id);
  };
  collect(children);
  return {
    id: 'map',
    layoutOptions,
    children,
    edges: wires.map(({ id, from, to, row }): ElkEdge => ({
      id,
      sources: [cards.has(from) ? mapAnchor(from, 'out') : from],
      targets: [cards.has(to) ? mapAnchor(to, 'in', row ?? undefined) : to],
    })),
  };
}

/** Every card's and frame's place, and each wire's route, from a result laid out in the root's coordinates. */
function readPlacement(result: ElkNode, wires: readonly DrawnWire[]): MapPlacement {
  const cards = new Map<string, MapPoint>();
  const frames = new Map<string, MapBox>();
  const read = (nodes: readonly ElkNode[]) => {
    for (const { id, x = 0, y = 0, width = 0, height = 0, children } of nodes) {
      if (!children) {
        cards.set(id, { x, y });
        continue;
      }
      frames.set(id, { x, y, width, height });
      read(children);
    }
  };
  read(result.children ?? []);
  const routes = new Map<string, MapPoint[]>();
  const routed = (node: ElkNode) => {
    for (const { id, sections = [] } of node.edges ?? []) {
      routes.set(id, sections.flatMap(({ startPoint, bendPoints = [], endPoint }) => [startPoint, ...bendPoints, endPoint])
        .filter((point, index, all) => !index || point.x !== all[index - 1].x || point.y !== all[index - 1].y));
    }
    for (const child of node.children ?? []) routed(child);
  };
  routed(result);
  return {
    cards,
    frames,
    wires: new Map(wires.map((wire) => [wire.id, { ...wire, points: routes.get(wire.id) ?? [] }])),
    width: result.width ?? 0,
    height: result.height ?? 0,
  };
}

type Layouter = Pick<InstanceType<typeof ELK>, 'layout'>;

/**
 * Places the map with an ELK instance, keeping the result for each of the last `remembered` inputs, so that an input
 * seen again is not laid out again.
 */
export function mapPlacer(elk: () => Layouter, remembered = 8) {
  const kept = new Map<string, Promise<MapPlacement>>();
  return (scene: MapPlacementInput, frames: Frames, style: MapWireStyle = 'group'): Promise<MapPlacement> => {
    const wires = mapWires(scene, style);
    const graph = mapElkGraph(scene, frames, wires);
    const key = JSON.stringify(graph);
    let placement = kept.get(key);
    if (placement) kept.delete(key);
    else placement = elk().layout(graph).then((result) => readPlacement(result, wires));
    kept.set(key, placement);
    if (kept.size > remembered) kept.delete(kept.keys().next().value!);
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
