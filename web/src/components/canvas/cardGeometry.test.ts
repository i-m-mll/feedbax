import { describe, expect, it } from 'vitest';
import { kinkUnder, route, separate, spread, type Box, type Point, type RoutedWire } from './cardGeometry';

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

/** The steps under `kinkUnder` between two runs heading the same way. */
function kinks(points: readonly Point[]) {
  return points.slice(1, -2).filter((b, index) => {
    const [a, c, d] = [points[index], points[index + 2], points[index + 3]];
    const vertical = b.x === c.x;
    const [along, off] = vertical ? ['x', 'y'] as const : ['y', 'x'] as const;
    return b[off] !== c[off] && Math.abs(b[off] - c[off]) < kinkUnder && (b[along] - a[along]) * (d[along] - c[along]) > 0;
  }).length;
}

/** How many times two polylines cross each other. */
function crossings(p: readonly Point[], q: readonly Point[]) {
  let count = 0;
  p.slice(1).forEach((b, i) => q.slice(1).forEach((d, j) => {
    const [a, c] = [p[i], q[j]];
    const r = { x: b.x - a.x, y: b.y - a.y }, s = { x: d.x - c.x, y: d.y - c.y };
    const by = r.x * s.y - r.y * s.x;
    if (by === 0) return;
    const t = ((c.x - a.x) * s.y - (c.y - a.y) * s.x) / by, u = ((c.x - a.x) * r.y - (c.y - a.y) * r.x) / by;
    if (t > 0 && t < 1 && u > 0 && u < 1) count += 1;
  }));
  return count;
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

  it('draws ports a few pixels out of level as one straight wire, not a wire with a kink', () => {
    const a = { x: 0, y: 0, width: 100, height: 30 }, b = { x: 400, y: 6, width: 100, height: 30 };
    expect(route([a, b], { from: right(a), to: left(b), leaves: 1, enters: 1 }, options)).toEqual([right(a), left(b)]);
  });

  it('keeps the step of ports too far out of level for a straight line', () => {
    const a = { x: 0, y: 0, width: 100, height: 30 }, b = { x: 143, y: 11, width: 100, height: 30 };
    const points = route([a, b], { from: right(a), to: left(b), leaves: 1, enters: 1 }, options)!;
    expect(points).toHaveLength(4);
  });

  it('goes around a card standing on the line between nearly level ports and leaves no kink', () => {
    const a = { x: 0, y: 0, width: 100, height: 30 }, wall = { x: 150, y: 0, width: 100, height: 40 };
    const b = { x: 400, y: 6, width: 100, height: 30 };
    const points = route([a, wall, b], { from: right(a), to: left(b), leaves: 1, enters: 1 }, options)!;
    expect(crosses(points, wall)).toBe(false);
    expect(kinks(points)).toBe(0);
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

  it('puts the wire that turns inside the other on the side it turns to, so the two do not cross', () => {
    // Both turn up at each end of their shared run, and the run of `b` lies below that of `a`: left there, b's turns would cross a.
    const a = [{ x: -20, y: 50 }, { x: 0, y: 50 }, { x: 0, y: 100 }, { x: 200, y: 100 }, { x: 200, y: 50 }, { x: 220, y: 50 }];
    const b = [{ x: 30, y: 20 }, { x: 50, y: 20 }, { x: 50, y: 102 }, { x: 150, y: 102 }, { x: 150, y: 20 }, { x: 170, y: 20 }];
    const shown = spread(new Map([['a', { net: 'a', points: a }], ['b', { net: 'b', points: b }]]), [], 6);
    expect(crossings(a, b)).toBeGreaterThan(0);
    expect(crossings(shown.get('a')!, shown.get('b')!)).toBe(0);
  });

  it('nests two wires from a card back to itself that share every corner, whichever is listed first', () => {
    // Both leave on the right, pass under the card and enter on the left, on the same lines; the lower pair of ports is innermost.
    const card = { x: 0, y: 0, width: 180, height: 118 };
    const loop = (from: number, to: number) => [
      { x: 180, y: from }, { x: 196, y: from }, { x: 196, y: 134 }, { x: -16, y: 134 }, { x: -16, y: to }, { x: 0, y: to },
    ];
    const wires: [string, RoutedWire][] = [['outer', { net: 'a', points: loop(84, 40) }], ['inner', { net: 'b', points: loop(106, 62) }]];
    for (const listed of [wires, [...wires].reverse()]) {
      const shown = spread(new Map(listed), [card], 6);
      expect(crossings(shown.get('outer')!, shown.get('inner')!)).toBe(0);
      expect(shown.get('inner')![2].y).toBeLessThan(shown.get('outer')![2].y);
    }
  });

  it('straightens a step between two runs of a wire when no card stands within the gap, and keeps it when one does', () => {
    const bump = [{ x: 0, y: 0 }, { x: 30, y: 0 }, { x: 30, y: 5 }, { x: 170, y: 5 }, { x: 170, y: 0 }, { x: 200, y: 0 }];
    const free = spread(new Map([['w', { net: 'w', points: bump }]]), [], 6).get('w')!;
    expect(kinks(free)).toBe(0);
    const card = { x: 60, y: -40, width: 80, height: 37 };
    const held = spread(new Map([['w', { net: 'w', points: bump }]]), [card], 6).get('w')!;
    expect(held).toEqual(bump);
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
