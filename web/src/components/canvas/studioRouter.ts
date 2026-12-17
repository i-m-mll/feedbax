import { directRoute, route, spread, type Box, type Point, type RoutedWire, type Wiring } from './cardGeometry';
import type { Wire, WireRouter } from './wireRouter';

const overlaps = (points: readonly Point[], box: Box) => points.slice(1).some((b, index) => {
  const a = points[index];
  return Math.min(a.x, b.x) < box.x + box.width && Math.max(a.x, b.x) > box.x
    && Math.min(a.y, b.y) < box.y + box.height && Math.max(a.y, b.y) > box.y;
});
const grown = (box: Box, by: number): Box => ({ x: box.x - by, y: box.y - by, width: box.width + 2 * by, height: box.height + 2 * by });
const sameBox = (a: Box, b: Box) => a.x === b.x && a.y === b.y && a.width === b.width && a.height === b.height;

/**
 * Studio's router: each wire routed by itself around the cards, then spread apart in shared channels. While a card is
 * dragged only the wires that meet a moved card, at an end or on their way, are routed again.
 */
export function studioRouter(wiring: Wiring, gap: number): WireRouter {
  let cards = new Map<string, Box>(), wires = new Map<string, Wire>(), routed = new Map<string, RoutedWire>();
  return {
    route(nextCards, nextWires, dragging) {
      const placed = [...nextCards.values()];
      const moved = dragging ? [...nextCards].flatMap(([id, box]) => {
        const before = cards.get(id);
        return before && sameBox(before, box) ? [] : [box, ...before ? [before] : []];
      }).map((box) => grown(box, wiring.clearance)) : undefined;
      const next = new Map<string, RoutedWire>();
      for (const [id, wire] of nextWires) {
        const prior = routed.get(id);
        const same = prior && JSON.stringify(wires.get(id)) === JSON.stringify(wire);
        next.set(id, moved && same && !moved.some((box) => overlaps(prior.points, box)) ? prior : {
          net: wire.net, points: route(placed, wire.ends, wiring) ?? directRoute(wire.ends, wiring),
        });
      }
      cards = new Map(nextCards);
      wires = new Map(nextWires);
      routed = next;
      return spread(routed, placed, gap);
    },
    dispose() {},
  };
}
