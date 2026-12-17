import { Position, useStoreApi, type Edge, type InternalNode, type Node, type ReactFlowState } from '@xyflow/react';
import { createContext, useContext, useLayoutEffect, useState, useSyncExternalStore, type ReactNode } from 'react';
import type { Box, Heading, Point, Wiring } from './cardGeometry';
import { useWireRouter, type Wire, type WireRouter } from './wireRouter';

type Geometry = {
  cards: Map<string, Box>; wires: Map<string, Wire>; carried: { cards: Map<string, Box>; wires: Map<string, Wire> }; dragging: boolean;
};

/**
 * Every routed wire of one canvas, kept as the canvas changes. Placed wires are routed by one router around the placed
 * cards. Wires routed aside, by a second router around every card, move no placed wire: a carried card's wires, since the
 * card is not yet on the canvas, and lines drawn beside the wires.
 */
class Routes {
  private shown = new Map<string, Point[]>();
  private listeners = new Map<string, Set<() => void>>();
  private routers?: { placed: WireRouter; aside: WireRouter };
  private geometry?: Geometry;
  private aside = new Map<string, Wire>();
  private placedKey = '';
  private asideKey = '';

  get(id: string) { return this.shown.get(id); }

  listen(id: string, listener: () => void) {
    const set = this.listeners.get(id) ?? new Set();
    this.listeners.set(id, set);
    set.add(listener);
    return () => { set.delete(listener); };
  }

  use(routers: { placed: WireRouter; aside: WireRouter } | undefined) {
    this.routers = routers;
    this.placedKey = this.asideKey = '';
    this.route();
  }

  update(geometry: Geometry) {
    this.geometry = geometry;
    this.route();
  }

  /** Routes `wire` aside as `id`, or stops routing it when undefined. */
  setAside(id: string, wire: Wire | undefined) {
    if (wire) this.aside.set(id, wire);
    else this.aside.delete(id);
    this.route();
  }

  private route() {
    const { routers, geometry } = this;
    if (!routers || !geometry) return;
    const { cards, wires, carried, dragging } = geometry;
    const placedKey = JSON.stringify([dragging, [...cards], [...wires]]);
    const placed = placedKey === this.placedKey ? undefined : routers.placed.route(cards, wires, dragging);
    const everyCard = new Map([...cards, ...carried.cards]), asideWires = new Map([...carried.wires, ...this.aside]);
    const asideKey = JSON.stringify([[...everyCard], [...asideWires]]);
    const aside = asideKey === this.asideKey ? undefined : routers.aside.route(everyCard, asideWires, false);
    this.placedKey = placedKey;
    this.asideKey = asideKey;
    if (!placed && !aside) return;
    const shown = new Map([...placed ?? this.pick(wires), ...aside ?? this.pick(asideWires)]);
    const changed = [...this.shown.keys()].filter((id) => !shown.has(id));
    for (const [id, points] of shown) {
      const before = this.shown.get(id);
      if (before && JSON.stringify(before) === JSON.stringify(points)) shown.set(id, before);
      else changed.push(id);
    }
    this.shown = shown;
    for (const id of changed) this.listeners.get(id)?.forEach((listener) => listener());
  }

  private pick(wires: ReadonlyMap<string, Wire>) {
    return [...wires.keys()].flatMap((id) => {
      const points = this.shown.get(id);
      return points ? [[id, points] as const] : [];
    });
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

function geometry(state: ReactFlowState, routes: (edge: Edge) => boolean, carried: (node: Node) => boolean): Geometry {
  const cards = new Map<string, Box>(), placed = new Map<string, Box>(), carriedCards = new Map<string, Box>();
  for (const [id, node] of state.nodeLookup) {
    if (node.hidden || !node.measured.width || !node.measured.height) continue;
    const box = { ...node.internals.positionAbsolute, width: node.measured.width, height: node.measured.height };
    cards.set(id, box);
    (carried(node) ? carriedCards : placed).set(id, box);
  }
  const wires = new Map<string, Wire>(), carriedWires = new Map<string, Wire>();
  for (const edge of state.edges) {
    const source = state.nodeLookup.get(edge.source), target = state.nodeLookup.get(edge.target);
    if (edge.hidden || !source || !target || !cards.has(edge.source) || !cards.has(edge.target) || !routes(edge)) continue;
    const from = handlePoint(source, edge.sourceHandle, 'source'), to = handlePoint(target, edge.targetHandle, 'target');
    if (!from || !to) continue;
    const leaves: Heading = from.right ? 1 : -1, enters: Heading = to.right ? -1 : 1;
    (placed.has(edge.source) && placed.has(edge.target) ? wires : carriedWires).set(edge.id, {
      net: `${edge.source} ${edge.sourceHandle ?? ''}`, source: edge.source, target: edge.target,
      ends: { from: from.point, to: to.point, leaves, enters },
    });
  }
  return { cards: placed, wires, carried: { cards: carriedCards, wires: carriedWires }, dragging: state.nodes.some((node) => node.dragging) };
}

/**
 * Routes the wires of the React Flow canvas around it, with the router chosen in Settings, for `useWireRoute`. `routes`
 * chooses the wires routed; the rest draw themselves. `carried` tells the cards being carried onto the canvas, which
 * wires do not route around.
 */
export function WireRoutes({ wiring, gap, routes, carried = notCarried, children }: {
  wiring: Wiring; gap: number; routes: (edge: Edge) => boolean; carried?: (node: Node) => boolean; children: ReactNode;
}) {
  const store = useStoreApi();
  const [router] = useState(() => new Routes());
  const placed = useWireRouter(wiring, gap), aside = useWireRouter(wiring, gap);
  useLayoutEffect(() => router.use(placed && aside && { placed, aside }), [router, placed, aside]);
  useLayoutEffect(() => {
    const update = () => router.update(geometry(store.getState(), routes, carried));
    update();
    return store.subscribe(update);
  }, [store, router, routes, carried]);
  return <RoutesContext.Provider value={router}>{children}</RoutesContext.Provider>;
}

function useRoutes() {
  const router = useContext(RoutesContext);
  if (!router) throw new Error('A routed wire requires WireRoutes');
  return router;
}

/** The routed points of wire `id`, from its source's port to its target's; undefined until the canvas has measured both. */
export function useWireRoute(id: string) {
  const router = useRoutes();
  return useSyncExternalStore((listener) => router.listen(id, listener), () => router.get(id));
}

/**
 * The points of `wire`, a line drawn beside the canvas's wires, routed aside as `id` around every card without moving
 * any wire; undefined while there is no wire or it is not yet routed.
 */
export function useAsideRoute(id: string, wire: Wire | undefined) {
  const router = useRoutes();
  const key = wire && JSON.stringify(wire);
  useLayoutEffect(() => {
    if (!key) return;
    router.setAside(id, JSON.parse(key) as Wire);
    return () => router.setAside(id, undefined);
  }, [router, id, key]);
  const points = useSyncExternalStore((listener) => router.listen(id, listener), () => router.get(id));
  return wire ? points : undefined;
}
