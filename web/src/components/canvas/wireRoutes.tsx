import { Position, useStoreApi, type Edge, type InternalNode, type Node, type ReactFlowState } from '@xyflow/react';
import { createContext, useContext, useLayoutEffect, useState, useSyncExternalStore, type ReactNode } from 'react';
import { directRoute, route, spread, type Box, type Heading, type Point, type RoutedWire, type WireEnds, type Wiring } from './cardGeometry';

type Wire = { net: string; ends: WireEnds };

const overlaps = (points: readonly Point[], box: Box) => points.slice(1).some((b, index) => {
  const a = points[index];
  return Math.min(a.x, b.x) < box.x + box.width && Math.max(a.x, b.x) > box.x
    && Math.min(a.y, b.y) < box.y + box.height && Math.max(a.y, b.y) > box.y;
});
const grown = (box: Box, by: number): Box => ({ x: box.x - by, y: box.y - by, width: box.width + 2 * by, height: box.height + 2 * by });

/**
 * Every routed wire of one canvas, kept as the canvas changes. While a card is dragged only the wires that meet it, at an
 * end or on their way, are routed again, so a drag frame stays within its budget; when no card is dragged, all are.
 * A carried card is not yet on the canvas: no placed wire routes around it, and its own wires route around every card
 * without moving any placed wire.
 */
class Routes {
  private cards = new Map<string, Box>();
  private wires = new Map<string, Wire>();
  private routed = new Map<string, RoutedWire>();
  private shown = new Map<string, Point[]>();
  private listeners = new Map<string, Set<() => void>>();
  private key = '';
  private carried = new Map<string, Point[]>();

  constructor(private readonly wiring: Wiring, private readonly gap: number) {}

  get(id: string) { return this.shown.get(id) ?? this.carried.get(id); }

  listen(id: string, listener: () => void) {
    const set = this.listeners.get(id) ?? new Set();
    this.listeners.set(id, set);
    set.add(listener);
    return () => { set.delete(listener); };
  }

  update(cards: Map<string, Box>, wires: Map<string, Wire>, carried: { cards: Box[]; wires: Map<string, Wire> }, dragging: boolean) {
    const placed = [...cards.values()], all = [...placed, ...carried.cards];
    const shownCarried = new Map([...carried.wires].map(([id, wire]) => {
      const points = route(all, wire.ends, this.wiring) ?? directRoute(wire.ends, this.wiring);
      const before = this.carried.get(id);
      return [id, before && JSON.stringify(before) === JSON.stringify(points) ? before : points] as const;
    }));
    const changedCarried = [...new Set([...this.carried.keys(), ...shownCarried.keys()])]
      .filter((id) => this.carried.get(id) !== shownCarried.get(id));
    this.carried = shownCarried;
    changedCarried.forEach((id) => this.listeners.get(id)?.forEach((listener) => listener()));
    const key = JSON.stringify([dragging, [...cards], [...wires]]);
    if (key === this.key) return;
    this.key = key;
    const moved = dragging ? [...cards].flatMap(([id, box]) => {
      const before = this.cards.get(id);
      return before && before.x === box.x && before.y === box.y && before.width === box.width && before.height === box.height
        ? [] : [box, ...before ? [before] : []];
    }).map((box) => grown(box, this.wiring.clearance)) : undefined;
    const routed = new Map<string, RoutedWire>();
    for (const [id, wire] of wires) {
      const prior = this.routed.get(id);
      const same = prior && JSON.stringify(this.wires.get(id)) === JSON.stringify(wire);
      routed.set(id, moved && same && !moved.some((box) => overlaps(prior.points, box)) ? prior : {
        net: wire.net, points: route(placed, wire.ends, this.wiring) ?? directRoute(wire.ends, this.wiring),
      });
    }
    this.cards = cards;
    this.wires = wires;
    this.routed = routed;
    const shown = spread(routed, this.gap, this.wiring.clearance * 0.8);
    const changed = [...this.shown.keys()].filter((id) => !shown.has(id));
    for (const [id, points] of shown) {
      const before = this.shown.get(id);
      if (before && JSON.stringify(before) === JSON.stringify(points)) shown.set(id, before);
      else changed.push(id);
    }
    this.shown = shown;
    for (const id of changed) this.listeners.get(id)?.forEach((listener) => listener());
  }
}

const notCarried = () => false;

const RoutesContext = createContext<Routes | null>(null);

function handlePoint(node: InternalNode, id: string | null | undefined, own: 'source' | 'target') {
  const bounds = node.internals.handleBounds;
  const handles = [...bounds?.[own] ?? [], ...bounds?.[own === 'source' ? 'target' : 'source'] ?? []];
  const handle = id == null ? handles[0] : handles.find((each) => each.id === id);
  if (!handle) return undefined;
  const { x, y } = node.internals.positionAbsolute;
  const right = handle.position === Position.Right;
  return { point: { x: x + handle.x + (right ? handle.width : 0), y: y + handle.y + handle.height / 2 }, right };
}

function geometry(state: ReactFlowState, routes: (edge: Edge) => boolean, carried: (node: Node) => boolean) {
  const cards = new Map<string, Box>(), placed = new Map<string, Box>();
  for (const [id, node] of state.nodeLookup) {
    if (node.hidden || !node.measured.width || !node.measured.height) continue;
    const box = { ...node.internals.positionAbsolute, width: node.measured.width, height: node.measured.height };
    cards.set(id, box);
    if (!carried(node)) placed.set(id, box);
  }
  const wires = new Map<string, Wire>(), carriedWires = new Map<string, Wire>();
  for (const edge of state.edges) {
    const source = state.nodeLookup.get(edge.source), target = state.nodeLookup.get(edge.target);
    if (edge.hidden || !source || !target || !cards.has(edge.source) || !cards.has(edge.target) || !routes(edge)) continue;
    const from = handlePoint(source, edge.sourceHandle, 'source'), to = handlePoint(target, edge.targetHandle, 'target');
    if (!from || !to) continue;
    const leaves: Heading = from.right ? 1 : -1, enters: Heading = to.right ? -1 : 1;
    (placed.has(edge.source) && placed.has(edge.target) ? wires : carriedWires).set(edge.id, { net: `${edge.source} ${edge.sourceHandle ?? ''}`, ends: { from: from.point, to: to.point, leaves, enters } });
  }
  const carriedCards = [...cards].flatMap(([id, box]) => placed.has(id) ? [] : [box]);
  return { cards: placed, wires, carried: { cards: carriedCards, wires: carriedWires }, dragging: state.nodes.some((node) => node.dragging) };
}

/**
 * Routes the wires of the React Flow canvas around it orthogonally, around its cards and spread apart in shared channels,
 * for `useWireRoute`. `routes` chooses the wires routed; the rest draw themselves. `carried` tells the cards being carried
 * onto the canvas, which wires do not route around.
 */
export function WireRoutes({ wiring, gap, routes, carried = notCarried, children }: {
  wiring: Wiring; gap: number; routes: (edge: Edge) => boolean; carried?: (node: Node) => boolean; children: ReactNode;
}) {
  const store = useStoreApi();
  const [router] = useState(() => new Routes(wiring, gap));
  useLayoutEffect(() => {
    const update = () => {
      const { cards, wires, carried: carrying, dragging } = geometry(store.getState(), routes, carried);
      router.update(cards, wires, carrying, dragging);
    };
    update();
    return store.subscribe(update);
  }, [store, router, routes, carried]);
  return <RoutesContext.Provider value={router}>{children}</RoutesContext.Provider>;
}

/** The routed points of wire `id`, from its source's port to its target's; undefined until the canvas has measured both. */
export function useWireRoute(id: string) {
  const router = useContext(RoutesContext);
  if (!router) throw new Error('A routed wire requires WireRoutes');
  return useSyncExternalStore((listener) => router.listen(id, listener), () => router.get(id));
}
