import { describe, expect, it } from 'vitest';
import { route, separate, spread, type Box, type Point } from './cardGeometry';

const options = { clearance: 10, bend: 40 };
const right = (box: Box): Point => ({ x: box.x + box.width, y: box.y + box.height / 2 });
const left = (box: Box): Point => ({ x: box.x, y: box.y + box.height / 2 });

/** Whether the polyline passes through the inside of `box`. */
function crosses(points: readonly Point[], box: Box) {
  return points.slice(1).some((b, index) => {
    const a = points[index];
    const [x0, x1, y0, y1] = [Math.min(a.x, b.x), Math.max(a.x, b.x), Math.min(a.y, b.y), Math.max(a.y, b.y)];
    return x0 < box.x + box.width && x1 > box.x && y0 < box.y + box.height && y1 > box.y;
  });
}

describe('route', () => {
  it('runs straight between cards in a row', () => {
    const a = { x: 0, y: 0, width: 100, height: 30 }, b = { x: 200, y: 0, width: 100, height: 30 };
    expect(route([a, b], { from: right(a), to: left(b), leaves: 1, enters: 1 }, options)).toEqual([right(a), left(b)]);
  });

  it('goes around a card standing between source and target instead of through it', () => {
    const a = { x: 0, y: 0, width: 100, height: 30 }, wall = { x: 150, y: -40, width: 100, height: 110 };
    const b = { x: 300, y: 0, width: 100, height: 30 };
    const points = route([a, wall, b], { from: right(a), to: left(b), leaves: 1, enters: 1 }, options)!;
    expect(crosses(points, wall)).toBe(false);
    expect(points[1].x).toBeGreaterThan(points[0].x);
    expect(points.at(-2)!.x).toBeLessThan(points.at(-1)!.x);
  });

  it('loops a wire to a card on its left around both cards, leaving right and entering left', () => {
    const a = { x: 300, y: 0, width: 100, height: 30 }, b = { x: 0, y: 0, width: 100, height: 30 };
    const points = route([a, b], { from: right(a), to: left(b), leaves: 1, enters: 1 }, options)!;
    expect(crosses(points, a) || crosses(points.slice(1, -1), b)).toBe(false);
    expect(points[1].x).toBeGreaterThan(points[0].x);
    expect(points.at(-2)!.x).toBeLessThan(points.at(-1)!.x);
  });

  it('leaves a flipped card from the side its output is drawn on and enters a flipped card on its right', () => {
    const a = { x: 300, y: 0, width: 100, height: 30 }, b = { x: 0, y: 0, width: 100, height: 30 };
    const points = route([a, b], { from: left(a), to: right(b), leaves: -1, enters: -1 }, options)!;
    expect(points).toEqual([left(a), right(b)]);
  });

  it('keeps clear of a card on the way back from a flipped chain', () => {
    const a = { x: 300, y: 0, width: 100, height: 30 }, wall = { x: 150, y: -40, width: 100, height: 110 };
    const b = { x: 0, y: 0, width: 100, height: 30 };
    const points = route([a, wall, b], { from: left(a), to: right(b), leaves: -1, enters: -1 }, options)!;
    expect(crosses(points, wall)).toBe(false);
  });
});

describe('spread', () => {
  it('moves two wires sharing a channel apart, keeps the outer one outside, and leaves their ports where they are', () => {
    // Two return wires running under one card: the wider one, whose ends are further out, encloses the narrower.
    const inner = [{ x: 100, y: 0 }, { x: 110, y: 0 }, { x: 110, y: 50 }, { x: -10, y: 50 }, { x: -10, y: 0 }, { x: 0, y: 0 }];
    const outer = [{ x: 100, y: 10 }, { x: 130, y: 10 }, { x: 130, y: 50 }, { x: -30, y: 50 }, { x: -30, y: 10 }, { x: 0, y: 10 }];
    const shown = spread(new Map([['inner', { net: 'a', points: inner }], ['outer', { net: 'b', points: outer }]]), [], 6);
    const runY = (id: string) => shown.get(id)![2].y;
    expect(runY('outer')).toBeGreaterThan(runY('inner'));
    expect(runY('outer') - runY('inner')).toBe(6);
    expect(shown.get('inner')![0]).toEqual(inner[0]);
    expect(shown.get('outer')!.at(-1)).toEqual(outer.at(-1));
  });

  it('keeps branches of one signal together', () => {
    const one = [{ x: 0, y: 0 }, { x: 10, y: 0 }, { x: 10, y: 50 }, { x: 200, y: 50 }, { x: 200, y: 80 }, { x: 210, y: 80 }];
    const two = [{ x: 0, y: 0 }, { x: 10, y: 0 }, { x: 10, y: 50 }, { x: 150, y: 50 }, { x: 150, y: 90 }, { x: 160, y: 90 }];
    const shown = spread(new Map([['one', { net: 'a', points: one }], ['two', { net: 'a', points: two }]]), [], 6);
    expect(shown.get('one')).toEqual(one);
    expect(shown.get('two')).toEqual(two);
  });
  it('spreads runs of different nets that lie a few pixels apart, keeping their order and staying off the cards', () => {
    // Three wires climbing a 40 px corridor between two cards, on 100, 102 and 104: drawn as one line, they cannot be told apart.
    const cards = [{ x: 0, y: 0, width: 80, height: 200 }, { x: 120, y: 0, width: 80, height: 200 }];
    const climb = (x: number, net: string) => ({ net, points: [{ x: 60, y: 210 + x }, { x, y: 210 + x }, { x, y: -10 }, { x: 140, y: -10 }] });
    const wires = new Map([['a', climb(100, 'a')], ['b', climb(102, 'b')], ['c', climb(104, 'c')]]);
    const xs = [...spread(wires, cards, 6).values()].map((points) => points[1].x);
    expect(xs[1] - xs[0]).toBeGreaterThanOrEqual(6);
    expect(xs[2] - xs[1]).toBeGreaterThanOrEqual(6);
    expect(xs[0]).toBeGreaterThanOrEqual(80 + 6);
    expect(xs[2]).toBeLessThanOrEqual(120 - 6);
  });

  it('shares a corridor evenly among more wires than fit at the full gap', () => {
    const cards = [{ x: 0, y: 0, width: 80, height: 200 }, { x: 100, y: 0, width: 80, height: 200 }];
    const climb = (x: number, net: string) => ({ net, points: [{ x: 60, y: 210 + x }, { x, y: 210 + x }, { x, y: -10 }, { x: 140, y: -10 }] });
    const wires = new Map(['a', 'b', 'c', 'd'].map((net, rank) => [net, climb(89 + rank, net)]));
    const xs = [...spread(wires, cards, 6).values()].map((points) => points[1].x);
    const steps = [80, ...xs, 100].slice(1).map((x, rank) => x - [80, ...xs][rank]);
    for (const step of steps) expect(step).toBeCloseTo(4);
  });
});

describe('separate', () => {
  it('moves a card off one placed before it and leaves clear cards where they are', () => {
    const boxes = [{ x: 0, y: 0, width: 100, height: 30 }, { x: 20, y: 10, width: 100, height: 30 }, { x: 400, y: 0, width: 100, height: 30 }];
    const [first, second, third] = separate(boxes, 20);
    expect(first).toEqual({ x: 0, y: 0 });
    expect(second).toEqual({ x: 20, y: 50 });
    expect(third).toEqual({ x: 400, y: 0 });
  });
});
