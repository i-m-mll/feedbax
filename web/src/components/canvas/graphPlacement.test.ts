import ELK from 'elkjs/lib/elk.bundled.js';
import { describe, expect, it, vi } from 'vitest';
import controllerDynamics from './fixtures/controller-dynamics.json';
import gammaAxis from './fixtures/gamma-axis.json';
import jointEquilibria from './fixtures/joint-equilibria.json';
import levelSpread from './fixtures/level-spread.json';
import { graphPlacer, type PlacementGraph } from './graphPlacement';

/** Analyze graphs captured from rlrmp3, in the capture's form: a port's `y` is its offset from the card's top. */
type Captured = {
  cards: { id: string; width: number; height: number; ports: { id: string | null; side: string; direction: string; y: number }[] }[];
  wires: { source: string; target: string; sourcePort: string | null; targetPort: string | null }[];
};
const fixtures = { controllerDynamics, gammaAxis, jointEquilibria, levelSpread } as Record<string, Captured>;

const portKey = (port: Captured['cards'][number]['ports'][number]) => port.id ?? port.direction;
/** The port a wire ends on, found as the capture's scorer finds it. */
function portOf({ cards }: Captured, card: string, id: string | null, direction: string) {
  const { ports } = cards.find((each) => each.id === card)!;
  return ports.find((port) => port.id === id && port.direction === direction) ?? ports.find((port) => port.id === id)
    ?? ports.find((port) => port.direction === direction)!;
}

function placementGraph(captured: Captured): PlacementGraph {
  return {
    cards: captured.cards.map(({ id, width, height, ports }) => ({
      id, width, height, ports: ports.map((port) => ({ id: portKey(port), side: port.side as 'left' | 'right', offset: port.y })),
    })),
    wires: captured.wires.map(({ source, target, sourcePort, targetPort }) => ({
      source: { card: source, port: portKey(portOf(captured, source, sourcePort, 'output')) },
      target: { card: target, port: portKey(portOf(captured, target, targetPort, 'input')) },
    })),
    direction: 'right', gaps: { column: 48, card: 16 },
  };
}

/** Pairs of wires into one card whose inputs are one way up and whose sources' outputs the other, of all such pairs. */
function inputOrder(captured: Captured, at: ReadonlyMap<string, { x: number; y: number }>) {
  const ends = captured.wires.map(({ source, target, sourcePort, targetPort }) => ({
    target,
    from: at.get(source)!.y + portOf(captured, source, sourcePort, 'output').y,
    to: at.get(target)!.y + portOf(captured, target, targetPort, 'input').y,
  }));
  let pairs = 0, reversed = 0;
  ends.forEach((a, index) => ends.slice(index + 1).forEach((b) => {
    if (a.target !== b.target || Math.abs(a.to - b.to) < 1 || Math.abs(a.from - b.from) < 1) return;
    pairs += 1;
    if ((a.to - b.to) * (a.from - b.from) < 0) reversed += 1;
  }));
  return { pairs, reversed };
}

function overlapping(boxes: { x: number; y: number; width: number; height: number }[]) {
  return boxes.flatMap((a, index) => boxes.slice(index + 1).filter((b) =>
    a.x < b.x + b.width - 1 && b.x < a.x + a.width - 1 && a.y < b.y + b.height - 1 && b.y < a.y + a.height - 1));
}

describe('graphPlacement', () => {
  it('places captured Analyze graphs with no overlap, their inputs in the order of the outputs that feed them', async () => {
    const place = graphPlacer(() => new ELK());
    let pairs = 0, reversed = 0;
    for (const captured of Object.values(fixtures)) {
      const at = await place(placementGraph(captured));
      expect(overlapping(captured.cards.map((card) => ({ ...card, ...at.get(card.id)! })))).toEqual([]);
      const order = inputOrder(captured, at);
      pairs += order.pairs;
      reversed += order.reversed;
    }
    // The prototype that chose this layout reversed 6 of 36 pairs on these graphs (7 of 93 over every captured Analyze graph).
    expect(pairs).toBeGreaterThan(30);
    expect(reversed).toBeLessThanOrEqual(6);
  });

  it('leaves a fixed card where it is and places the free cards clear of it', async () => {
    const graph = placementGraph(fixtures.gammaAxis);
    const free = await graphPlacer(() => new ELK())(graph);
    const [first, second] = graph.cards;
    // Fixed where the free layout put the second card, so the layout would overlap it unless the free cards move off.
    const fixed = { ...graph, cards: graph.cards.map((card) => card === first ? { ...card, fixed: free.get(second.id)! } : card) };
    const at = await graphPlacer(() => new ELK())(fixed);
    expect(at.has(first.id)).toBe(false);
    const boxes = graph.cards.map((card) => ({ ...card, ...(card === first ? free.get(second.id)! : at.get(card.id)!) }));
    expect(overlapping(boxes)).toEqual([]);
  });

  it('lays out a graph shown again only once', async () => {
    const elk = new ELK();
    const layout = vi.spyOn(elk, 'layout');
    const place = graphPlacer(() => elk);
    const first = await place(placementGraph(fixtures.levelSpread));
    const again = await place(placementGraph(fixtures.levelSpread));
    expect(again).toEqual(first);
    expect(layout).toHaveBeenCalledTimes(1);
  });
});
