import dagre from '@dagrejs/dagre';

export type ArrangeCard = { id: string; width: number; height: number };
/**
 * A signal wire runs from `source` to `target`; `delayed` when it carries a Delay. A physical connection has no
 * direction: it only keeps its cards close.
 */
export type ArrangeWire = { source: string; target: string; physical: boolean; delayed: boolean };
export type Arranged = { x: number; y: number; flipped: boolean };

const rankGap = 64, cardGap = 32, bandGap = 40;
const enter = '\u0000enter', leave = '\u0000leave';

type Graph = ReadonlyMap<string, readonly string[]>;
type Placed = Map<string, Arranged>;

/** The strongly connected components of `ids` under `next`. */
function components(ids: Iterable<string>, next: Graph) {
  const index = new Map<string, number>(), low = new Map<string, number>(), stack: string[] = [], held = new Set<string>();
  const found: Set<string>[] = [];
  let counter = 0;
  const visit = (id: string) => {
    index.set(id, counter);
    low.set(id, counter++);
    stack.push(id);
    held.add(id);
    for (const to of next.get(id) ?? []) {
      if (!index.has(to)) {
        visit(to);
        low.set(id, Math.min(low.get(id)!, low.get(to)!));
      } else if (held.has(to)) low.set(id, Math.min(low.get(id)!, index.get(to)!));
    }
    if (low.get(id) !== index.get(id)) return;
    const component = new Set<string>();
    for (let member = stack.pop()!; ; member = stack.pop()!) {
      held.delete(member);
      component.add(member);
      if (member === id) break;
    }
    found.push(component);
  };
  for (const id of ids) if (!index.has(id)) visit(id);
  return found;
}

/** How many wires from `start` each card reached from it lies. */
function distances(start: string, next: Graph) {
  const found = new Map([[start, 0]]), queue = [start];
  while (queue.length) {
    const id = queue.shift()!;
    for (const to of next.get(id) ?? []) if (!found.has(to)) { found.set(to, found.get(id)! + 1); queue.push(to); }
  }
  return found;
}

function reversed(next: Graph) {
  const back = new Map<string, string[]>();
  for (const [from, tos] of next) for (const to of tos) back.set(to, [...back.get(to) ?? [], from]);
  return back;
}

/**
 * The cards on a path from `enter` to `leave` that passes no card twice. Outside a loop that is every card reached from
 * `enter` that reaches `leave`; inside one, a card counts when such a path enters the loop, passes it and leaves.
 */
function forwardCards(ids: readonly string[], next: Graph) {
  const back = reversed(next);
  const reached = distances(enter, next), reaching = distances(leave, back);
  const forward = new Set<string>();
  for (const loop of components(ids, next)) {
    const live = [...loop].filter((id) => reached.has(id) && reaching.has(id));
    if (!live.length) continue;
    if (loop.size === 1) { forward.add(live[0]); continue; }
    const entries = live.filter((id) => (back.get(id) ?? []).some((from) => !loop.has(from) && reached.has(from)));
    const exits = new Set(live.filter((id) => (next.get(id) ?? []).some((to) => !loop.has(to) && reaching.has(to))));
    const path: string[] = [];
    const walk = (id: string) => {
      path.push(id);
      if (exits.has(id)) path.forEach((each) => forward.add(each));
      for (const to of next.get(id) ?? []) if (loop.has(to) && !path.includes(to)) walk(to);
      path.pop();
    };
    entries.forEach(walk);
  }
  forward.delete(enter);
  forward.delete(leave);
  return forward;
}

/** The connected groups of `ids` under wires in either direction. */
function groups(ids: ReadonlySet<string>, next: Graph) {
  const linked = new Map<string, string[]>([...ids].map((id) => [id, []]));
  for (const [from, tos] of next) for (const to of tos) {
    if (ids.has(from) && ids.has(to)) { linked.get(from)!.push(to); linked.get(to)!.push(from); }
  }
  const found: string[][] = [], seen = new Set<string>();
  for (const id of ids) {
    if (seen.has(id)) continue;
    const group = [...distances(id, linked).keys()];
    group.forEach((each) => seen.add(each));
    found.push(group);
  }
  return found;
}

type Level = {
  cards: ReadonlySet<string>;
  /** Cards signals enter the level at, and cards they leave it from. */
  entries: readonly string[];
  exits: readonly string[];
  /** 1 left to right; -1 right to left, whose cards are flipped. */
  direction: 1 | -1;
};

function bounds(placed: Placed, size: ReadonlyMap<string, ArrangeCard>) {
  const x = Math.min(...[...placed.values()].map((at) => at.x)), y = Math.min(...[...placed.values()].map((at) => at.y));
  const width = Math.max(...[...placed].map(([id, at]) => at.x + size.get(id)!.width)) - x;
  const height = Math.max(...[...placed].map(([id, at]) => at.y + size.get(id)!.height)) - y;
  return { x, y, width, height };
}

/**
 * The cards of `level` placed relative to one another. Forward cards (on a path from an entry to an exit) are laid out
 * in the level's direction, with a loop that remains among them opened at a delayed wire; the rest of each loop with a
 * forward card is a return chain, a level of its own running the other way, placed beneath what it returns between.
 */
function arrangeLevel(level: Level, size: ReadonlyMap<string, ArrangeCard>, wires: readonly ArrangeWire[]): Placed {
  const signal = wires.filter(({ physical, source, target }) => !physical && source !== target
    && level.cards.has(source) && level.cards.has(target));
  const next = new Map<string, string[]>([[enter, [...level.entries]], [leave, []]]);
  for (const id of level.cards) next.set(id, []);
  for (const { source, target } of signal) next.get(source)!.push(target);
  for (const id of level.exits) next.get(id)!.push(leave);
  const forward = forwardCards([enter, ...level.cards, leave], next);
  const returning = new Set(components(level.cards, next).filter((loop) => loop.size > 1 && [...loop].some((id) => forward.has(id)))
    .flatMap((loop) => [...loop].filter((id) => !forward.has(id))));
  const laid = new Set([...level.cards].filter((id) => !returning.has(id)));

  // A loop that remains among the laid cards opens at a delayed wire, the one whose source lies furthest from the
  // entries; a delayed wire in no loop runs forward like any other.
  const distance = distances(enter, next);
  const opened = new Set<ArrangeWire>();
  const among = signal.filter(({ source, target }) => laid.has(source) && laid.has(target));
  const directed = () => {
    const graph = new Map<string, string[]>([...laid].map((id) => [id, []]));
    for (const wire of among) {
      if (opened.has(wire)) graph.get(wire.target)!.push(wire.source);
      else graph.get(wire.source)!.push(wire.target);
    }
    return graph;
  };
  for (;;) {
    const loops = components(laid, directed()).filter((loop) => loop.size > 1);
    const chosen = loops.flatMap((loop) => among.filter((wire) => wire.delayed && !opened.has(wire)
      && loop.has(wire.source) && loop.has(wire.target)).sort((a, b) =>
      (distance.get(b.source) ?? -1) - (distance.get(a.source) ?? -1) || wires.indexOf(a) - wires.indexOf(b)).slice(0, 1));
    if (!chosen.length) break;
    chosen.forEach((wire) => opened.add(wire));
  }

  const layout = new dagre.graphlib.Graph({ multigraph: true })
    .setGraph({ rankdir: level.direction === 1 ? 'LR' : 'RL', ranksep: rankGap, nodesep: cardGap })
    .setDefaultEdgeLabel(() => ({}));
  for (const id of laid) layout.setNode(id, { width: size.get(id)!.width, height: size.get(id)!.height });
  wires.forEach((wire, index) => {
    const { source, target } = wire;
    if (!laid.has(source) || !laid.has(target) || source === target) return;
    if (opened.has(wire)) layout.setEdge(target, source, {}, String(index));
    else layout.setEdge(source, target, {}, String(index));
  });
  dagre.layout(layout);
  const placed: Placed = new Map();
  for (const id of laid) {
    const { x, y } = layout.node(id), { width, height } = size.get(id)!;
    placed.set(id, { x: x - width / 2, y: y - height / 2, flipped: level.direction === -1 });
  }

  const bottom = Math.max(0, ...[...placed].map(([id, { y }]) => y + size.get(id)!.height));
  const right = (id: string) => placed.get(id)!.x + size.get(id)!.width;
  const chains = groups(returning, next).map((chain) => {
    const members = new Set(chain);
    const from = signal.filter(({ source, target }) => members.has(target) && laid.has(source));
    const to = signal.filter(({ source, target }) => members.has(source) && laid.has(target));
    const inner = arrangeLevel({
      cards: members, direction: level.direction === 1 ? -1 : 1,
      entries: [...new Set(from.map(({ target }) => target))], exits: [...new Set(to.map(({ source }) => source))],
    }, size, wires);
    const ends = [...from.map(({ source }) => source), ...to.map(({ target }) => target)];
    const low = Math.min(...ends.map((id) => placed.get(id)!.x)), high = Math.max(...ends.map(right));
    return { inner, box: bounds(inner, size), low, high };
  }).sort((a, b) => (a.high - a.low) - (b.high - b.low));
  const bands: { low: number; high: number; tier: number; height: number }[] = [];
  for (const { inner, box, low, high } of chains) {
    const middle = (low + high) / 2;
    const extent = { low: Math.min(low, middle - box.width / 2), high: Math.max(high, middle + box.width / 2) };
    const tier = 1 + Math.max(-1, ...bands.filter((band) => band.low < extent.high && extent.low < band.high).map((band) => band.tier));
    bands.push({ ...extent, tier, height: box.height });
    let top = bottom + bandGap;
    for (let above = 0; above < tier; above += 1) {
      top += Math.max(0, ...bands.filter((band) => band.tier === above).map((band) => band.height)) + bandGap;
    }
    for (const [id, at] of inner) placed.set(id, { ...at, x: at.x - box.x + middle - box.width / 2, y: at.y - box.y + top });
  }
  return placed;
}

/**
 * Positions and flips for a graph's cards, `inputs` at the left and `outputs` at the right, never flipped. The graph
 * between them is one level, entered where `inputs` feeds it and left where it feeds `outputs`.
 */
export function arrange(cards: readonly ArrangeCard[], wires: readonly ArrangeWire[], inputs: string, outputs: string): Map<string, Arranged> {
  const size = new Map(cards.map((card) => [card.id, card]));
  const inner = new Set(cards.map(({ id }) => id).filter((id) => id !== inputs && id !== outputs));
  const known = wires.filter(({ source, target }) => size.has(source) && size.has(target));
  const signal = known.filter(({ physical }) => !physical);
  const placed: Placed = inner.size ? arrangeLevel({
    cards: inner, direction: 1,
    entries: [...new Set(signal.filter(({ source, target }) => source === inputs && inner.has(target)).map(({ target }) => target))],
    exits: [...new Set(signal.filter(({ source, target }) => target === outputs && inner.has(source)).map(({ source }) => source))],
  }, size, known) : new Map();
  const box = placed.size ? bounds(placed, size) : { x: 0, y: 0, width: 0, height: 0 };
  if (size.has(inputs)) placed.set(inputs, { x: box.x - rankGap - size.get(inputs)!.width, y: box.y, flipped: false });
  if (size.has(outputs)) placed.set(outputs, { x: box.x + box.width + rankGap, y: box.y, flipped: false });
  const left = Math.min(...[...placed.values()].map(({ x }) => x)), up = Math.min(...[...placed.values()].map(({ y }) => y));
  return new Map([...placed].map(([id, at]) => [id, { ...at, x: Math.round(at.x - left + 18), y: Math.round(at.y - up + 38) }]));
}
