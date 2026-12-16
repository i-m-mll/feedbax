import { describe, expect, it } from 'vitest';
import type { Box, Point } from './cardGeometry';
import { libavoidRouter } from './libavoidRouter';
import { studioRouter } from './studioRouter';
import type { Wire, WireRouter } from './wireRouter';

const wiring = { clearance: 16, bend: 40 };

/** Whether the polyline passes through the inside of `box`. */
function enters(points: readonly Point[], box: Box) {
  return points.slice(1).some((b, index) => {
    const a = points[index];
    return Math.min(a.x, b.x) < box.x + box.width && Math.max(a.x, b.x) > box.x
      && Math.min(a.y, b.y) < box.y + box.height && Math.max(a.y, b.y) > box.y;
  });
}

/** A source feeding two readers, one behind a wall card and one to its left, with each port just outside its card. */
function canvas(wallY: number) {
  const cards = new Map<string, Box>([
    ['source', { x: 0, y: 0, width: 120, height: 60 }],
    ['wall', { x: 200, y: wallY, width: 80, height: 200 }],
    ['reader', { x: 360, y: 20, width: 120, height: 60 }],
    ['behind', { x: -300, y: 200, width: 120, height: 60 }],
  ]);
  const port = (card: string, right: boolean, y: number): Point => {
    const box = cards.get(card)!;
    return { x: right ? box.x + box.width + 3 : box.x - 3, y: box.y + y };
  };
  const wires = new Map<string, Wire>([
    ['ahead', { net: 'source out', source: 'source', target: 'reader', ends: { from: port('source', true, 30), to: port('reader', false, 30), leaves: 1, enters: 1 } }],
    ['back', { net: 'source out', source: 'source', target: 'behind', ends: { from: port('source', true, 30), to: port('behind', false, 30), leaves: 1, enters: 1 } }],
    ['free', { net: 'reader out', source: 'reader', ends: { from: port('reader', true, 30), to: { x: 700, y: 300 }, leaves: 1, enters: 1 } }],
  ]);
  return { cards, wires };
}

describe.each([
  ['Studio', async () => studioRouter(wiring, 6)],
  ['libavoid', () => libavoidRouter(wiring, 6)],
] as const)('%s router', (_name, make: () => Promise<WireRouter> | WireRouter) => {
  it('gives each wire a path from its ends that enters no card, and again after a card is dragged', async () => {
    const router = await make();
    for (const [wallY, dragging] of [[-80, false], [-40, true], [-120, true]] as const) {
      const { cards, wires } = canvas(wallY);
      const paths = router.route(cards, wires, dragging);
      for (const [id, { ends }] of wires) {
        const points = paths.get(id)!;
        expect(points[0]).toEqual(ends.from);
        expect(points.at(-1)).toEqual(ends.to);
        expect(points.slice(1).every((b, index) => b.x === points[index].x || b.y === points[index].y)).toBe(true);
        for (const box of cards.values()) expect(enters(points, box)).toBe(false);
      }
    }
    router.dispose();
  });
});
