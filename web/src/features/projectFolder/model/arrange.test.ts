import ELK from 'elkjs/lib/elk.bundled.js';
import { describe, expect, it } from 'vitest';
import { graphPlacer } from '../../../components/canvas/graphPlacement';
import { arranged, arrangement } from './arrange';

const place = graphPlacer(() => new ELK());

/** A graph from `wires` written `source>target`; every card 180 by 60, with one input port and one output port. */
async function graph(lines: string[], aspectRatio = 100) {
  const pairs = lines.map((line) => line.split('>') as [string, string]);
  const ids = [...new Set(pairs.flat())];
  const cards = ids.map((id) => ({
    id, width: 180, height: 60, ports: [{ id: 'in', side: 'left' as const, offset: 30 }, { id: 'out', side: 'right' as const, offset: 30 }],
  }));
  const wires = pairs.map(([source, target]) => ({ source: { card: source, port: 'out' }, target: { card: target, port: 'in' } }));
  const placed = arranged(await place(arrangement(cards, wires, aspectRatio)));
  const leftToRight = (...names: string[]) => names.map((name) => placed.get(name)!.x)
    .every((x, index, all) => index === 0 || all[index - 1] + 90 <= x);
  return { placed, leftToRight };
}

describe('arrange', () => {
  it('reads a loop in the order a step computes it, the wire that closes it running back', async () => {
    // rlrmp3's delayed point mass: the plant's state returns to the split through a Delay.
    const { leftToRight } = await graph([
      'in>goal', 'goal>error', 'goal>out', 'plant>split', 'split>error', 'split>negate', 'split>feedback', 'error>feedback',
      'negate>feedback', 'feedback>sensed', 'noise>sensed', 'sensed>controllerInput', 'sensed>out', 'in>controllerInput',
      'controllerInput>cell', 'cell>readout', 'readout>drive', 'readout>out', 'drive>plant', 'in>plant', 'plant>out',
    ]);
    expect(leftToRight('in', 'goal', 'error', 'feedback', 'sensed', 'controllerInput', 'cell', 'readout', 'drive', 'plant')).toBe(true);
  });

  it('wraps a chain wider than the view into rows', async () => {
    const chain = Array.from({ length: 12 }, (_, index) => `c${index}`);
    const lines = chain.slice(1).map((card, index) => `${chain[index]}>${card}`);
    const wide = await graph(lines);
    const wrapped = await graph(lines, 1.5);
    const extent = ({ placed }: { placed: Map<string, { x: number; y: number }> }) => {
      const xs = [...placed.values()].map(({ x }) => x), ys = [...placed.values()].map(({ y }) => y);
      return { width: Math.max(...xs) + 180 - Math.min(...xs), height: Math.max(...ys) + 60 - Math.min(...ys) };
    };
    expect(extent(wide).width / extent(wide).height).toBeGreaterThan(10);
    expect(extent(wrapped).width / extent(wrapped).height).toBeLessThan(4);
  });
});
