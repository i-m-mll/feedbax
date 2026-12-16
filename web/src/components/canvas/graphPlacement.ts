import type ELK from 'elkjs/lib/elk-api.js';
import type { ElkNode } from 'elkjs/lib/elk-api.js';
import { separate, type Point } from './cardGeometry';

export type PortSide = 'left' | 'right';
/** A port on a card's side, `offset` below the card's top. */
export type PlacementPort = { readonly id: string; readonly side: PortSide; readonly offset: number };
export type PlacementCard = {
  readonly id: string;
  readonly width: number;
  readonly height: number;
  readonly ports: readonly PlacementPort[];
  /** Where the card stays; a free card is placed clear of it. */
  readonly fixed?: Point;
  /** The card goes in the first column or the last. */
  readonly column?: 'first' | 'last';
};
/** A card, and the port on it when the wire ends on one. */
export type PlacementEnd = { readonly card: string; readonly port?: string };
export type PlacementWire = { readonly source: PlacementEnd; readonly target: PlacementEnd };
export type PlacementGraph = {
  readonly cards: readonly PlacementCard[];
  readonly wires: readonly PlacementWire[];
  /** Between columns, and between cards in a column. */
  readonly gaps: { readonly column: number; readonly card: number };
  /** Width over height of the view: when given, columns that would make the graph wider are wrapped into rows beneath. */
  readonly aspectRatio?: number;
};

export type Layouter = Pick<InstanceType<typeof ELK>, 'layout'>;

const portId = (card: string, port: string) => `${card}\u0000${port}`;

function elkEnd(end: PlacementEnd, ports: ReadonlySet<string>) {
  if (end.port === undefined) return end.card;
  const id = portId(end.card, end.port);
  return ports.has(id) ? id : end.card;
}

/** The ELK graph that places `graph`; also the key its result is kept by. */
export function placementInput({ cards, wires, gaps, aspectRatio }: PlacementGraph): ElkNode {
  const ports = new Set(cards.flatMap((card) => card.ports.map((port) => portId(card.id, port.id))));
  const known = new Set(cards.map(({ id }) => id));
  return {
    id: 'graph',
    layoutOptions: {
      'elk.algorithm': 'layered',
      'elk.direction': 'RIGHT',
      // A wire that closes a loop runs back beneath the cards rather than round them, by its ports.
      'elk.layered.feedbackEdges': 'true',
      'elk.edgeRouting': 'ORTHOGONAL',
      'elk.layered.nodePlacement.strategy': 'BRANDES_KOEPF',
      // Over the captured Analyze graphs, more sweeps than the default 7 reverse 6 of 93 input pairs rather than 8.
      'elk.layered.thoroughness': '30',
      'elk.layered.considerModelOrder.strategy': 'NODES_AND_EDGES',
      'elk.separateConnectedComponents': 'false',
      'elk.spacing.nodeNode': String(gaps.card),
      'elk.layered.spacing.nodeNodeBetweenLayers': String(gaps.column),
      'elk.spacing.edgeNode': '12',
      'elk.spacing.edgeEdge': '8',
      'elk.layered.spacing.edgeNodeBetweenLayers': '12',
      'elk.layered.spacing.edgeEdgeBetweenLayers': '8',
      'elk.padding': '[top=0,left=0,bottom=0,right=0]',
      ...aspectRatio && { 'elk.layered.wrapping.strategy': 'MULTI_EDGE', 'elk.aspectRatio': String(aspectRatio) },
    },
    children: cards.map((card) => ({
      id: card.id, width: card.width, height: card.height,
      layoutOptions: {
        'elk.portConstraints': 'FIXED_POS',
        ...card.column && { 'elk.layered.layering.layerConstraint': card.column === 'first' ? 'FIRST' : 'LAST' },
      },
      ports: card.ports.map((port) => ({
        id: portId(card.id, port.id), x: port.side === 'left' ? 0 : card.width, y: port.offset, width: 0, height: 0,
        layoutOptions: { 'elk.port.side': port.side === 'left' ? 'WEST' : 'EAST' },
      })),
    })),
    edges: wires.filter(({ source, target }) => known.has(source.card) && known.has(target.card) && source.card !== target.card)
      .map(({ source, target }, index) => ({ id: `wire${index}`, sources: [elkEnd(source, ports)], targets: [elkEnd(target, ports)] })),
  };
}

/**
 * Where each free card of `graph` goes. A fixed card is laid out with the rest and stays where it is: the layout is
 * moved by the fixed cards' mean displacement, and each free card then moves off any card before it, fixed cards first.
 */
export function readPlacement(graph: PlacementGraph, result: ElkNode): Map<string, Point> {
  const laid = new Map((result.children ?? []).map(({ id, x = 0, y = 0 }) => [id, { x, y }]));
  const fixed = graph.cards.filter((card) => card.fixed);
  const shift = fixed.length ? {
    x: fixed.reduce((total, card) => total + card.fixed!.x - laid.get(card.id)!.x, 0) / fixed.length,
    y: fixed.reduce((total, card) => total + card.fixed!.y - laid.get(card.id)!.y, 0) / fixed.length,
  } : { x: 0, y: 0 };
  const order = [...fixed, ...graph.cards.filter((card) => !card.fixed)];
  const boxes = order.map((card) => {
    const at = card.fixed ?? { x: laid.get(card.id)!.x + shift.x, y: laid.get(card.id)!.y + shift.y };
    return { ...at, width: card.width, height: card.height };
  });
  const placed = fixed.length ? separate(boxes, graph.gaps.card) : boxes;
  return new Map(order.flatMap((card, index) => card.fixed ? [] : [[card.id, { x: placed[index].x, y: placed[index].y }]]));
}

/**
 * Places graphs with an ELK instance, keeping the last `remembered` results by their input, so a graph shown again is
 * not laid out again.
 */
export function graphPlacer(elk: () => Layouter, remembered = 32) {
  const laid = new Map<string, Promise<ElkNode>>();
  return async (graph: PlacementGraph): Promise<Map<string, Point>> => {
    const input = placementInput(graph);
    const key = JSON.stringify(input);
    let result = laid.get(key);
    if (result) laid.delete(key);
    else result = elk().layout(input);
    laid.set(key, result);
    if (laid.size > remembered) laid.delete(laid.keys().next().value!);
    return readPlacement(graph, await result);
  };
}
