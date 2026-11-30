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

type Wall = { left: number; right: number; top: number; bottom: number };

/**
 * The orthogonal wire between `ends` that keeps `clearance` from every card and costs least, counting each bend as `bend`
 * of length; undefined when the cards leave no such wire. A card whose clearance holds an end is not avoided.
 */
export function route(cards: readonly Box[], { from, to, leaves, enters }: WireEnds, { clearance, bend }: Wiring): Point[] | undefined {
  const start = { x: from.x + leaves * clearance, y: from.y }, end = { x: to.x - enters * clearance, y: to.y };
  const holds = (wall: Wall, { x, y }: Point) => x > wall.left && x < wall.right && y > wall.top && y < wall.bottom;
  const walls = cards.map((card): Wall => ({
    left: card.x - clearance, right: card.x + card.width + clearance, top: card.y - clearance, bottom: card.y + card.height + clearance,
  })).filter((wall) => !holds(wall, start) && !holds(wall, end));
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
  return corners.reverse().filter((point, index, all) => index === 0 || point.x !== all[index - 1].x || point.y !== all[index - 1].y)
    .filter((point, index, all) => index === 0 || index === all.length - 1
      || (point.x !== all[index - 1].x || point.x !== all[index + 1].x) && (point.y !== all[index - 1].y || point.y !== all[index + 1].y));
}

/** The orthogonal wire between `ends` with no cards to avoid. */
export function directRoute(ends: WireEnds, wiring: Wiring) {
  return route([], ends, wiring)!;
}

/** A routed wire: `net` names the signal it carries, and wires of one net may share a channel. */
export type RoutedWire = { net: string; points: readonly Point[] };

type Run = {
  wire: string; net: string; index: number; at: number; low: number; high: number; lowTurn: number; highTurn: number;
  floor: number; ceiling: number;
};

/**
 * The wires with parallel runs of different nets that share a corridor spread at least `gap` apart, and `gap` from the
 * cards on either side, or spaced evenly across the corridor where it is narrower. Runs move as little as that allows, keep
 * their order across the corridor, and runs on one coordinate are ordered so the spreading adds no crossing where the
 * turns at their ends allow it. Runs of one net move together, and a wire's first and last runs, at its ports, stay.
 */
export function spread(wires: ReadonlyMap<string, RoutedWire>, cards: readonly Box[], gap: number): Map<string, Point[]> {
  const result = new Map([...wires].map(([id, wire]) => [id, wire.points.map((point) => ({ ...point }))]));
  for (const across of [true, false]) {
    const [along, off] = across ? ['x', 'y'] as const : ['y', 'x'] as const;
    const [length, depth] = across ? ['width', 'height'] as const : ['height', 'width'] as const;
    const runs: Run[] = [];
    for (const [wire, { net, points }] of wires) {
      for (let index = 1; index < points.length - 2; index += 1) {
        const a = points[index], b = points[index + 1];
        if (across !== (a.y === b.y)) continue;
        const before = points[index - 1][off] - a[off], after = points[index + 2][off] - b[off];
        const forward = a[along] < b[along];
        const at = a[off], low = Math.min(a[along], b[along]), high = Math.max(a[along], b[along]);
        let floor = -Infinity, ceiling = Infinity;
        for (const card of cards) {
          if (card[along] >= high || card[along] + card[length] <= low) continue;
          if (card[off] + card[depth] <= at) floor = Math.max(floor, card[off] + card[depth]);
          else if (card[off] >= at) ceiling = Math.min(ceiling, card[off]);
        }
        runs.push({
          wire, net, index, at, low, high, floor, ceiling,
          lowTurn: Math.sign(forward ? before : after), highTurn: Math.sign(forward ? after : before),
        });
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
      nets.sort((a, b) => a.at - b.at || order(a.members[0], b.members[0]));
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
 * Negative when run `a` belongs on the lower side of the channel from `b`. At an end where both turn the same way, the
 * run reaching further out goes on the far side from the turn, so it encloses the other; where they turn apart, each
 * goes on the side it turns to.
 */
function order(a: Run, b: Run) {
  const low = a.lowTurn !== b.lowTurn ? a.lowTurn - b.lowTurn : a.low === b.low ? 0 : a.low < b.low ? -a.lowTurn : a.lowTurn;
  const high = a.highTurn !== b.highTurn ? a.highTurn - b.highTurn : a.high === b.high ? 0 : a.high > b.high ? -a.highTurn : a.highTurn;
  return Math.sign(low) + Math.sign(high) || (a.net < b.net ? -1 : 1);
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
