import ELK, { type ElkNode } from 'elkjs/lib/elk-api.js';
import elkWorkerUrl from 'elkjs/lib/elk-worker.min.js?url';
import { mapGroupId, type MapScene } from './mapGroups';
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
  'elk.edgeRouting': 'POLYLINE',
  'elk.hierarchyHandling': 'INCLUDE_CHILDREN',
};

const frameOptions = {
  'elk.padding': `[top=${mapFrameTitle + mapPadding / 2},left=${mapPadding},bottom=${mapPadding},right=${mapPadding}]`,
};

/** The anchor at which an edge ends on its reader: its input's row when the card draws one, else the card's own. */
function readerAnchor({ to, inputId, atInput }: MapEdge, frame: MapCardFrame | undefined) {
  const row = atInput ? mapAnchor(to, 'in', inputId!) : undefined;
  return row && frame?.anchors.has(row) ? row : mapAnchor(to, 'in');
}

/** A card's frame before it is measured. */
export const unmeasuredFrame: MapCardFrame = { width: mapCardWidth, height: 96, anchors: new Map() };

type Sizes = ReadonlyMap<string, { readonly width: number; readonly height: number }>;
export type MapPlacementInput = Pick<MapScene, 'order' | 'edges'>;

/**
 * The layout's input: one node per card in the author's order, an expanded group's cards inside a node of their own,
 * and one edge per map edge from its source's output port to its reader's input port. A card's ports are its output,
 * its own input and one per input with a row, in a fixed order whether or not the card draws the rows, so that a
 * card's density changes the space it takes and not the order of the cards.
 */
export function mapElkGraph(scene: MapPlacementInput, sizes: Sizes): ElkNode {
  const rows = new Map<string, Set<string>>();
  for (const { to, inputId, atInput } of scene.edges) if (atInput) (rows.get(to) ?? rows.set(to, new Set()).get(to)!).add(inputId!);
  const card = (id: string, inputs: readonly string[]): ElkNode => {
    const { width, height } = sizes.get(id) ?? unmeasuredFrame;
    // Ports are ordered clockwise from the top left, so the west side's run from the bottom up.
    const west = [mapAnchor(id, 'in'), ...inputs.map((input) => mapAnchor(id, 'in', input))].reverse();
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
  };
  const step = ({ id, inputs }: MapScene['steps'][number]) => card(id, inputs.map((input) => input.id).filter((input) => rows.get(id)?.has(input)));
  return {
    id: 'map',
    layoutOptions,
    children: scene.order.map((item) => {
      if (item.kind === 'step') return step(item.step);
      const id = mapGroupId(item.group.name);
      return item.group.collapsed ? card(id, []) : { id, layoutOptions: frameOptions, children: item.group.steps.map(step) };
    }),
    edges: scene.edges.map(({ id, from, to, inputId, atInput }) => ({
      id,
      sources: [mapAnchor(from, 'out')],
      targets: [mapAnchor(to, 'in', atInput ? inputId! : undefined)],
    })),
  };
}

function readPlacement(result: ElkNode): MapPlacement {
  const cards = new Map<string, MapPoint>();
  const frames = new Map<string, MapBox>();
  for (const { id, x = 0, y = 0, width = 0, height = 0, children } of result.children ?? []) {
    if (!children) {
      cards.set(id, { x, y });
      continue;
    }
    frames.set(id, { x, y, width, height });
    for (const child of children) cards.set(child.id, { x: x + (child.x ?? 0), y: y + (child.y ?? 0) });
  }
  return { cards, frames, width: result.width ?? 0, height: result.height ?? 0 };
}

type Layouter = Pick<InstanceType<typeof ELK>, 'layout'>;

/** Places cards with an ELK instance, remembering recent placements by their input. */
export function mapPlacer(elk: () => Layouter, remembered = 32) {
  const placements = new Map<string, Promise<MapPlacement>>();
  return (scene: MapPlacementInput, sizes: Sizes) => {
    const graph = mapElkGraph(scene, sizes);
    const key = JSON.stringify(graph);
    const known = placements.get(key);
    if (known) {
      placements.delete(key);
      placements.set(key, known);
      return known;
    }
    const placement = elk().layout(graph).then(readPlacement);
    placements.set(key, placement);
    if (placements.size > remembered) placements.delete(placements.keys().next().value!);
    return placement;
  };
}

let worker: InstanceType<typeof ELK> | undefined;

/** The map's placement of a plan's cards, laid out in a worker off the interaction path. */
export const placePipelineMap = mapPlacer(() => worker ??= new ELK({ workerUrl: elkWorkerUrl }));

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
