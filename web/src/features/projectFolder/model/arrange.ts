import type { Point } from '../../../components/canvas/cardGeometry';
import type { PlacementCard, PlacementGraph, PlacementWire } from '../../../components/canvas/graphPlacement';

const gaps = { column: 64, card: 32 };

/**
 * What Arrange lays out: every card with its ports on the sides the author's flips put them, every wire port to port,
 * and columns wrapped into rows beyond the view's `aspectRatio`. Flips are the author's: Arrange chooses none.
 */
export function arrangement(cards: readonly PlacementCard[], wires: readonly PlacementWire[], aspectRatio: number): PlacementGraph {
  return { cards, wires, gaps, aspectRatio };
}

/** The places of an arrangement, moved so that its top left lies where a graph's first card is drawn. */
export function arranged(places: ReadonlyMap<string, Point>): Map<string, Point> {
  const left = Math.min(...[...places.values()].map(({ x }) => x)), up = Math.min(...[...places.values()].map(({ y }) => y));
  return new Map([...places].map(([id, { x, y }]) => [id, { x: Math.round(x - left + 18), y: Math.round(y - up + 38) }]));
}
