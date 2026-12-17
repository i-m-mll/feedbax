export type Point = { x: number; y: number };
export type Box = { x: number; y: number; width: number; height: number };

const overlaps = (a: Box, b: Box, gap: number) =>
  a.x < b.x + b.width + gap && b.x < a.x + a.width + gap && a.y < b.y + b.height + gap && b.y < a.y + a.height + gap;

/** Where `box` goes among `placed` boxes: where it is, unless that is within `gap` of one, else the nearest clear height in its column. */
export function clearSpot(box: Box, placed: readonly Box[], gap: number): Point {
  const clear = (y: number) => !placed.some((other) => overlaps({ ...box, y }, other, gap));
  const heights = [box.y, ...placed.flatMap((other) => [other.y + other.height + gap, other.y - gap - box.height])];
  const y = heights.filter(clear).reduce((best, next) => Math.abs(next - box.y) < Math.abs(best - box.y) ? next : best, Infinity);
  return { x: box.x, y };
}

/** Each box's position in order, each clear of those before it. */
export function separate(boxes: readonly Box[], gap: number): Point[] {
  const placed: Box[] = [];
  return boxes.map((box) => {
    const at = clearSpot(box, placed, gap);
    placed.push({ ...box, ...at });
    return at;
  });
}

/** An SVG path through `points` with its corners rounded. */
export function roundedPath(points: readonly Point[], radius = 6) {
  let path = `M ${points[0].x},${points[0].y}`;
  for (let index = 1; index < points.length - 1; index += 1) {
    const a = points[index - 1], b = points[index], c = points[index + 1];
    const before = Math.min(radius, Math.hypot(b.x - a.x, b.y - a.y) / 2);
    const after = Math.min(radius, Math.hypot(c.x - b.x, c.y - b.y) / 2);
    path += ` L ${b.x + Math.sign(a.x - b.x) * before},${b.y + Math.sign(a.y - b.y) * before}`;
    path += ` Q ${b.x},${b.y} ${b.x + Math.sign(c.x - b.x) * after},${b.y + Math.sign(c.y - b.y) * after}`;
  }
  const last = points.at(-1)!;
  return `${path} L ${last.x},${last.y}`;
}

/** The way a wire runs where it meets a port: rightward (1) or leftward (-1). */
export type Heading = 1 | -1;
/** A wire's ends: it leaves `from` heading `leaves` and reaches `to` heading `enters`. */
export type WireEnds = { from: Point; to: Point; leaves: Heading; enters: Heading };
export type Wiring = { clearance: number; bend: number };

/** A step between two runs heading the same way is a kink, and is removed, when it is shorter than this. */
export const kinkUnder = 20;
/** The steepest slope, as rise over run, at which a wire between ports that are not level is drawn as one straight line. */
export const levelSlope = 0.05;

type Wall = { left: number; right: number; top: number; bottom: number };

/** Whether the segment from `a` to `b` passes through the inside of `wall`. */
function cuts(wall: Wall, a: Point, b: Point) {
  let low = 0, high = 1;
  for (const [from, by, least, most] of [[a.x, b.x - a.x, wall.left, wall.right], [a.y, b.y - a.y, wall.top, wall.bottom]]) {
    if (by === 0) {
      if (from <= least || from >= most) return false;
      continue;
    }
    const [near, far] = [(least - from) / by, (most - from) / by].sort((p, q) => p - q);
    low = Math.max(low, near);
    high = Math.min(high, far);
  }
  return low < high;
}

/**
 * The orthogonal wire between `ends` that keeps `clearance` from every card and costs least, counting each bend as `bend`
 * of length; undefined when the cards leave no such wire. A card whose clearance holds an end is not avoided. Ports facing
 * each other that are almost level, within `levelSlope`, are joined by one straight line when no card is in its way.
 */
export function route(cards: readonly Box[], { from, to, leaves, enters }: WireEnds, { clearance, bend }: Wiring): Point[] | undefined {
  const start = { x: from.x + leaves * clearance, y: from.y }, end = { x: to.x - enters * clearance, y: to.y };
  const holds = (wall: Wall, { x, y }: Point) => x > wall.left && x < wall.right && y > wall.top && y < wall.bottom;
  const wallAround = (card: Box, by: number): Wall => ({
    left: card.x - by, right: card.x + card.width + by, top: card.y - by, bottom: card.y + card.height + by,
  });
  const walls = cards.map((card) => wallAround(card, clearance)).filter((wall) => !holds(wall, start) && !holds(wall, end));
  if (leaves === enters && (to.x - from.x) * leaves >= 2 * clearance && Math.abs(to.y - from.y) < kinkUnder && Math.abs(to.y - from.y) <= levelSlope * Math.abs(to.x - from.x)
    && !walls.some((wall) => cuts(wall, start, end))) return [from, to];
  const lines = (values: number[]) => [...new Set(values)].sort((a, b) => a - b);
  const xs = lines([start.x, end.x, ...walls.flatMap((wall) => [wall.left, wall.right])]);
  const ys = lines([start.y, end.y, ...walls.flatMap((wall) => [wall.top, wall.bottom])]);
  const column = new Map(xs.map((x, index) => [x, index])), row = new Map(ys.map((y, index) => [y, index]));
  const rows = ys.length;
  /** Whether the step from grid point (i, j) to (i + 1, j), or to (i, j + 1), runs through a card. */
  const acrossBlocked = new Uint8Array(xs.length * rows), downBlocked = new Uint8Array(xs.length * rows);
  for (const wall of walls) {
    const i0 = column.get(wall.left)!, i1 = column.get(wall.right)!, j0 = row.get(wall.top)!, j1 = row.get(wall.bottom)!;
    for (let i = i0; i < i1; i += 1) for (let j = j0 + 1; j < j1; j += 1) acrossBlocked[i * rows + j] = 1;
    for (let i = i0 + 1; i < i1; i += 1) for (let j = j0; j < j1; j += 1) downBlocked[i * rows + j] = 1;
  }
  /** A grid point with the axis a wire there is heading along (0 across, 1 down): it turns in place, at the cost of a bend. */
  const state = (i: number, j: number, axis: number) => (i * rows + j) * 2 + axis;
  const cost = new Float64Array(xs.length * rows * 2).fill(Infinity);
  const prior = new Int32Array(cost.length).fill(-1);
  const goalI = column.get(end.x)!, goalJ = row.get(end.y)!;
  const origin = state(column.get(start.x)!, row.get(start.y)!, 0);
  const goal = state(goalI, goalJ, 0);
  const remaining = (i: number, j: number) => Math.abs(xs[i] - end.x) + Math.abs(ys[j] - end.y);
  cost[origin] = 0;
  const queue = new MinQueue();
  queue.push(origin, remaining(column.get(start.x)!, row.get(start.y)!));
  const visit = (from: number, i: number, j: number, axis: number, length: number) => {
    const next = state(i, j, axis);
    const total = cost[from] + length;
    if (total < cost[next]) {
      cost[next] = total;
      prior[next] = from;
      queue.push(next, total + remaining(i, j));
    }
  };
  for (let current = queue.pop(); current !== undefined; current = queue.pop()) {
    if (current === goal) break;
    const axis = current & 1, cell = current >> 1, i = Math.floor(cell / rows), j = cell % rows;
    if (axis === 0) {
      if (i + 1 < xs.length && !acrossBlocked[cell]) visit(current, i + 1, j, 0, xs[i + 1] - xs[i]);
      if (i > 0 && !acrossBlocked[cell - rows]) visit(current, i - 1, j, 0, xs[i] - xs[i - 1]);
    } else {
      if (j + 1 < rows && !downBlocked[cell]) visit(current, i, j + 1, 1, ys[j + 1] - ys[j]);
      if (j > 0 && !downBlocked[cell - 1]) visit(current, i, j - 1, 1, ys[j] - ys[j - 1]);
    }
    visit(current, i, j, 1 - axis, bend);
  }
  if (cost[goal] === Infinity) return undefined;
  const corners: Point[] = [to, end];
  for (let at = goal; prior[at] !== -1; at = prior[at]) {
    if (prior[at] >> 1 === at >> 1) corners.push({ x: xs[Math.floor((at >> 1) / rows)], y: ys[(at >> 1) % rows] });
  }
  corners.push(start, from);
  return simplified(corners.reverse());
}

/** `points` without repeated points, and without a point that two collinear segments pass through. */
function simplified(points: Point[]) {
  return points.filter((point, index, all) => index === 0 || point.x !== all[index - 1].x || point.y !== all[index - 1].y)
    .filter((point, index, all) => index === 0 || index === all.length - 1
      || (point.x !== all[index - 1].x || point.x !== all[index + 1].x) && (point.y !== all[index - 1].y || point.y !== all[index + 1].y));
}

/** The orthogonal wire between `ends` with no cards to avoid. */
export function directRoute(ends: WireEnds, wiring: Wiring) {
  return route([], ends, wiring)!;
}

/** A routed wire: `net` names the signal it carries, and wires of one net may share a channel. */
export type RoutedWire = { net: string; points: readonly Point[] };

/** The segment from `points[index]` to `points[index + 1]` as a run: where it lies, its span, and which way it turns at each end. */
type Span = { points: readonly Point[]; index: number; at: number; low: number; high: number; lowTurn: number; highTurn: number };
type Run = Span & { wire: string; net: string; floor: number; ceiling: number };

/** The run of `points` from `index` to `index + 1`; undefined for a wire's first or last segment, which has no turn at its port. */
function spanOf(points: readonly Point[], index: number): Span | undefined {
  if (index < 1 || index > points.length - 3) return undefined;
  const a = points[index], b = points[index + 1];
  const [along, off] = a.y === b.y ? ['x', 'y'] as const : ['y', 'x'] as const;
  const before = points[index - 1][off] - a[off], after = points[index + 2][off] - b[off];
  const forward = a[along] < b[along];
  return {
    points, index, at: a[off], low: Math.min(a[along], b[along]), high: Math.max(a[along], b[along]),
    lowTurn: Math.sign(forward ? before : after), highTurn: Math.sign(forward ? after : before),
  };
}

/**
 * The wires with parallel runs of different nets that share a corridor spread at least `gap` apart, and `gap` from the
 * cards on either side, or spaced evenly across the corridor where it is narrower. Runs move as little as that allows, keep
 * their order across the corridor, and runs on one coordinate are ordered so the spreading adds no crossing where the
 * turns at their ends allow it. Runs of one net move together, and a wire's first and last runs, at its ports, stay.
 */
export function spread(routed: ReadonlyMap<string, RoutedWire>, cards: readonly Box[], gap: number): Map<string, Point[]> {
  let leveled: Map<string, RoutedWire> | undefined;
  for (const [id, { net, points }] of routed) {
    if (!points.some((_, jog) => kinkAt(points, jog))) continue;
    const crossed = (wire: readonly Point[]) => {
      let count = 0;
      for (const [other, rival] of leveled ?? routed) if (other !== id && rival.net !== net) count += crossings(wire, rival.points);
      return count;
    };
    const level = levelled(points, cards, gap, crossed);
    if (level !== points) (leveled ??= new Map(routed)).set(id, { net, points: level });
  }
  const wires = leveled ?? routed;
  const result = new Map([...wires].map(([id, wire]) => [id, wire.points.map((point) => ({ ...point }))]));
  for (const across of [true, false]) {
    const [along, off] = across ? ['x', 'y'] as const : ['y', 'x'] as const;
    const [length, depth] = across ? ['width', 'height'] as const : ['height', 'width'] as const;
    const runs: Run[] = [];
    for (const [wire, { net, points }] of wires) {
      for (let index = 1; index < points.length - 2; index += 1) {
        if (across !== (points[index].y === points[index + 1].y)) continue;
        const span = spanOf(points, index)!;
        const { at, low, high } = span;
        let floor = -Infinity, ceiling = Infinity;
        for (const card of cards) {
          if (card[along] >= high || card[along] + card[length] <= low) continue;
          if (card[off] + card[depth] <= at) floor = Math.max(floor, card[off] + card[depth]);
          else if (card[off] >= at) ceiling = Math.min(ceiling, card[off]);
        }
        runs.push({ ...span, wire, net, floor, ceiling });
      }
    }
    const crowd = (a: Run, b: Run) => a.low < b.high && b.low < a.high && Math.abs(a.at - b.at) < gap
      && b.at > a.floor && b.at < a.ceiling && a.at > b.floor && a.at < b.ceiling;
    const group = runs.map((_, index) => index);
    const root = (index: number): number => group[index] === index ? index : group[index] = root(group[index]);
    runs.forEach((a, i) => runs.slice(i + 1).forEach((b, k) => { if (crowd(a, b)) group[root(i + 1 + k)] = root(i); }));
    const crowds = new Map<number, Run[]>();
    runs.forEach((run, index) => crowds.set(root(index), [...crowds.get(root(index)) ?? [], run]));
    for (const crowd of crowds.values()) shift(crowd);
    function shift(crowd: Run[]) {
      const byNet = new Map<string, Run[]>();
      for (const run of crowd) byNet.set(run.net, [...byNet.get(run.net) ?? [], run]);
      if (byNet.size < 2) return;
      const nets = [...byNet.values()].map((members) => ({ members, at: members.reduce((sum, run) => sum + run.at, 0) / members.length }));
      nets.sort((a, b) => a.at - b.at);
      untangle(nets);
      const walls = [Math.max(...crowd.map((run) => run.floor)), Math.min(...crowd.map((run) => run.ceiling))];
      const [floor, ceiling] = walls[0] <= walls[1] ? walls : Array<number>(2).fill((walls[0] + walls[1]) / 2);
      const step = Math.min(gap, (ceiling - floor) / (nets.length + 1));
      const top = ceiling - nets.length * step;
      const placed = nearestOrdered(nets.map((net, rank) => net.at - rank * step))
        .map((value, rank) => Math.min(Math.max(value, floor + step), top) + rank * step);
      nets.forEach(({ members, at }, rank) => {
        for (const run of members) {
          const points = result.get(run.wire)!;
          for (const point of [points[run.index], points[run.index + 1]]) point[off] += placed[rank] - at;
        }
      });
    }
  }
  return result;
}

/** How often the two polylines cross, where one runs through the other and not where they touch or run together. */
function crossings(a: readonly Point[], b: readonly Point[]) {
  let count = 0;
  for (let i = 1; i < a.length; i += 1) for (let j = 1; j < b.length; j += 1) {
    const r = { x: a[i].x - a[i - 1].x, y: a[i].y - a[i - 1].y }, t = { x: b[j].x - b[j - 1].x, y: b[j].y - b[j - 1].y };
    const by = r.x * t.y - r.y * t.x;
    if (Math.abs(by) < 1e-9) continue;
    const p = ((b[j - 1].x - a[i - 1].x) * t.y - (b[j - 1].y - a[i - 1].y) * t.x) / by;
    const q = ((b[j - 1].x - a[i - 1].x) * r.y - (b[j - 1].y - a[i - 1].y) * r.x) / by;
    if (p > 1e-6 && p < 1 - 1e-6 && q > 1e-6 && q < 1 - 1e-6) count += 1;
  }
  return count;
}

/** The axis along which the step at `points[jog]` lies if it is under `kinkUnder` between two runs heading the same way. */
function kinkAt(points: readonly Point[], jog: number) {
  if (jog < 1 || jog + 2 >= points.length) return undefined;
  const a = points[jog - 1], b = points[jog], c = points[jog + 1], d = points[jog + 2];
  const vertical = b.x === c.x;
  return Math.abs(vertical ? b.y - c.y : b.x - c.x) < kinkUnder && (vertical ? (b.x - a.x) * (d.x - c.x) : (b.y - a.y) * (d.y - c.y)) > 0
    ? vertical ? 'y' : 'x' : undefined;
}

/**
 * `route` with each step of under `kinkUnder` between two runs heading the same way removed, by moving whichever of the
 * two runs is not at a port onto the other's line, where that keeps `gap` from every card and `crossed` counts no more
 * crossings with other wires among the runs it moves.
 */
function levelled(route: readonly Point[], cards: readonly Box[], gap: number, crossed: (wire: readonly Point[]) => number) {
  let points = route;
  let walls: Wall[] | undefined;
  const clear = (wire: readonly Point[]) => {
    walls ??= cards.map((card) => ({ left: card.x - gap, right: card.x + card.width + gap, top: card.y - gap, bottom: card.y + card.height + gap }));
    return wire.slice(1, -2).every((point, index) => !walls!.some((wall) => cuts(wall, point, wire[index + 2])));
  };
  for (let found = true; found;) {
    found = false;
    for (let jog = 1; jog < points.length && !found; jog += 1) {
      const off = kinkAt(points, jog);
      if (!off) continue;
      const b = points[jog], c = points[jog + 1];
      for (const [moved, line, beyond] of [[jog + 1, b, jog + 3], [jog - 1, c, jog - 2]] as const) {
        if (moved < 1 || moved + 2 > points.length - 1) continue;
        const next = points.map((point, index) => index === moved || index === moved + 1 ? { ...point, [off]: line[off] } : point);
        const end = moved === jog + 1 ? moved + 1 : moved, was = points[end][off] - points[beyond][off];
        if ((next[end][off] - next[beyond][off]) * was < 0) continue;
        const [from, to] = moved === jog + 1 ? [jog, jog + 3] : [jog - 2, jog + 1];
        if (clear(next) && crossed(next.slice(from, to + 1)) <= crossed(points.slice(from, to + 1))) {
          points = simplified(next);
          found = true;
          break;
        }
      }
    }
  }
  return points;
}

/** The non-decreasing sequence nearest `values` in least squares (pool adjacent violators). */
function nearestOrdered(values: readonly number[]): number[] {
  const blocks: { sum: number; count: number }[] = [];
  for (const value of values) {
    blocks.push({ sum: value, count: 1 });
    while (blocks.length > 1) {
      const last = blocks.at(-1)!, prior = blocks.at(-2)!;
      if (prior.sum / prior.count <= last.sum / last.count) break;
      blocks.pop();
      prior.sum += last.sum;
      prior.count += last.count;
    }
  }
  return blocks.flatMap(({ sum, count }) => Array<number>(count).fill(sum / count));
}

/**
 * Negative when run `a` belongs on the lower side of the channel from `b`, positive for the upper side, and zero when
 * either order crosses as often. Wires cross only where the turns at the ends of runs that overlap lie inside each
 * other's span. At an end where both turn the same way, the run reaching further out goes on the far side from the turn,
 * so it encloses the other; where they turn apart, each goes on the side it turns to. Where both turn the same way at
 * the same point, the one reaching further out is the one whose next run lies further out in the channel it turns into.
 */
function order(a: Span, b: Span, follow = true): number {
  if (a.low >= b.high || b.low >= a.high) return 0;
  const beyond = (end: 'low' | 'high') => {
    if (!follow) return 0;
    const next = (run: Span) => {
      const forward = run.points[run.index].x + run.points[run.index].y < run.points[run.index + 1].x + run.points[run.index + 1].y;
      return spanOf(run.points, (end === 'low') === forward ? run.index - 1 : run.index + 1);
    };
    const [p, q] = [next(a), next(b)];
    return p && q ? Math.sign(order(p, q, false)) * (end === 'low' ? -1 : 1) : 0;
  };
  const reach = (end: 'low' | 'high') => a[end] !== b[end] ? (a[end] < b[end]) === (end === 'low') ? 1 : -1 : beyond(end);
  const low = a.lowTurn !== b.lowTurn ? a.lowTurn - b.lowTurn : -reach('low') * a.lowTurn;
  const high = a.highTurn !== b.highTurn ? a.highTurn - b.highTurn : -reach('high') * a.highTurn;
  return Math.sign(low) + Math.sign(high);
}

/**
 * Swaps neighbours that the turns of their runs order the other way, until none is left. Each swap removes one crossing and
 * adds none, since only that pair changes sides, so this ends; nets whose runs cannot be told apart keep their places.
 */
function untangle(nets: { members: Run[] }[]) {
  const before = (a: { members: Run[] }, b: { members: Run[] }) => {
    let total = 0;
    for (const run of a.members) for (const other of b.members) total += order(run, other);
    return total;
  };
  for (let swapped = true; swapped;) {
    swapped = false;
    for (let index = 1; index < nets.length; index += 1) {
      if (before(nets[index - 1], nets[index]) > 0) {
        [nets[index - 1], nets[index]] = [nets[index], nets[index - 1]];
        swapped = true;
      }
    }
  }
}

class MinQueue {
  private items: number[] = [];
  private keys: number[] = [];
  push(item: number, key: number) {
    let index = this.items.length;
    this.items.push(item);
    this.keys.push(key);
    while (index > 0) {
      const parent = (index - 1) >> 1;
      if (this.keys[parent] <= key) break;
      this.swap(index, parent);
      index = parent;
    }
  }
  pop() {
    if (!this.items.length) return undefined;
    const top = this.items[0];
    const lastItem = this.items.pop()!, lastKey = this.keys.pop()!;
    if (this.items.length) {
      this.items[0] = lastItem;
      this.keys[0] = lastKey;
      for (let index = 0; ;) {
        const left = index * 2 + 1, right = left + 1;
        let least = index;
        if (left < this.keys.length && this.keys[left] < this.keys[least]) least = left;
        if (right < this.keys.length && this.keys[right] < this.keys[least]) least = right;
        if (least === index) break;
        this.swap(index, least);
        index = least;
      }
    }
    return top;
  }
  private swap(a: number, b: number) {
    [this.items[a], this.items[b]] = [this.items[b], this.items[a]];
    [this.keys[a], this.keys[b]] = [this.keys[b], this.keys[a]];
  }
}
