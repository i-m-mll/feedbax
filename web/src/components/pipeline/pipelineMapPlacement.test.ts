import { expect, it } from 'vitest';
import type { PlanStepView } from '@/features/pipeline/planView';
import { layoutPipelineMap, mapAnchor, mapCardWidth } from './pipelineMapLayout';
import { mapGroupId, mapGroups, mapScene } from './mapGroups';
import { mapEdgePath, type MapCardFrame } from './pipelineMapPlacement';
import { placePipelineMap } from './pipelineMapWorker';

function step(id: string, ...sources: string[]): PlanStepView {
  return {
    id, label: id, kind: 'evaluate', sweeps: [], runs: [], group: null,
    inputs: sources.map((source, index) => ({ id: `in-${index}`, sourceStepId: source, sourceLabel: source })),
  };
}

function frames(steps: readonly PlanStepView[]) {
  return new Map<string, MapCardFrame>(steps.map(({ id }) => [id, {
    width: mapCardWidth, height: 80,
    anchors: new Map([[mapAnchor(id, 'in'), { x: 0, y: 20 }], [mapAnchor(id, 'out'), { x: mapCardWidth, y: 20 }]]),
  }]));
}

async function place(steps: PlanStepView[]) {
  const placement = await placePipelineMap(mapScene(layoutPipelineMap({ steps, edges: [] }), []), frames(steps));
  return placement.cards;
}

it('puts a step that reads no other step in the column before the step that reads it', async () => {
  const steps = [step('train'), step('evaluate', 'train'), step('analyse', 'evaluate'), step('figure'),
    step('report', 'analyse', 'figure')];
  const cards = await place(steps);
  expect(cards.get('figure')!.x).toBe(cards.get('analyse')!.x);
  expect(cards.get('figure')!.x).toBeGreaterThan(cards.get('train')!.x);
});

it('draws unconnected chains apart, though the author interleaved them', async () => {
  const steps = [step('a1'), step('b1'), step('a2', 'a1'), step('b2', 'b1'), step('a3', 'a2'), step('b3', 'b2')];
  const cards = await place(steps);
  const box = (ids: string[]) => {
    const xs = ids.map((id) => cards.get(id)!.x);
    const ys = ids.map((id) => cards.get(id)!.y);
    return { left: Math.min(...xs), right: Math.max(...xs) + mapCardWidth, top: Math.min(...ys), bottom: Math.max(...ys) + 80 };
  };
  const a = box(['a1', 'a2', 'a3']);
  const b = box(['b1', 'b2', 'b3']);
  const overlap = a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom;
  expect(overlap).toBe(false);
});

it('keeps every column in its place as cards grow taller', async () => {
  const steps = [step('train'), step('train_b'), step('conditions', 'train'), step('conditions_b', 'train'), step('analyze', 'conditions')];
  const scene = mapScene(layoutPipelineMap({ steps, edges: [] }), []);
  const columns = async (height: (id: string) => number) => {
    const sized = new Map([...frames(steps)].map(([id, frame]) => [id, { ...frame, height: height(id) }]));
    const { cards } = await placePipelineMap(scene, sized);
    return steps.map(({ id }) => cards.get(id)!.x);
  };
  const short = await columns(() => 36);
  const tall = await columns((id) => id === 'train' ? 68 : 89);
  tall.forEach((x, index) => expect(x).toBeCloseTo(short[index], 3));
});

it('keeps the author order between steps nothing else orders', async () => {
  const above = async (first: string, second: string) => {
    const cards = await place([step(first), step(second), step('compare', 'one', 'two')]);
    return cards.get(first)!.y < cards.get(second)!.y;
  };
  expect(await above('one', 'two')).toBe(true);
  expect(await above('two', 'one')).toBe(true);
});

it('ends an edge into an input with a row at that row, and others at the card', async () => {
  const reader = step('evaluate', 'train');
  const subset = { ...reader, inputs: [{ ...reader.inputs[0], subset: { terms: ['seed 1'] } }] };
  const steps = [step('train'), subset];
  const layout = layoutPipelineMap({ steps, edges: [] });
  const [edge] = layout.edges;
  const drawn = frames(steps);
  const row = { x: 0, y: 64 };
  const card = drawn.get('evaluate')!;
  const withRow = new Map(drawn).set('evaluate', { ...card, anchors: new Map([...card.anchors, [mapAnchor('evaluate', 'in', edge.row!), row]]) });
  const cards = (await placePipelineMap(mapScene(layout, []), withRow)).cards;
  const end = (shown: typeof edge) => mapEdgePath(shown, cards, withRow)!.split(' ').slice(-2).map(Number);
  const target = cards.get('evaluate')!;
  expect(end(edge)).toEqual([target.x + row.x, target.y + row.y]);
  expect(end({ ...edge, row: null })).toEqual([target.x, target.y + 20]);
});

it('draws a group\'s cards inside its frame, apart from the cards of the other chain it is laid out with', async () => {
  const grouped = (id: string, group: string, ...sources: string[]) => ({ ...step(id, ...sources), group });
  const steps = [step('a1'), step('b1'), grouped('a2', 'Imported', 'a1'), step('b2', 'b1', 'a2'), grouped('a3', 'Imported', 'b1')];
  const placement = await placePipelineMap(mapScene(layoutPipelineMap({ steps, edges: [] }), mapGroups(steps)), frames(steps));
  const frame = placement.frames.get(mapGroupId('Imported'))!;
  const inside = (id: string) => {
    const { x, y } = placement.cards.get(id)!;
    return x >= frame.x && y >= frame.y && x + mapCardWidth <= frame.x + frame.width && y + 80 <= frame.y + frame.height;
  };
  expect(['a2', 'a3'].every(inside)).toBe(true);
  expect(['a1', 'b1', 'b2'].some(inside)).toBe(false);
});

// Catches: a group of unconnected chains drawn as one tall column of cards.
it('packs a group\'s unconnected chains into rows, its chains still reading left to right', async () => {
  const grouped = (id: string, ...sources: string[]) => ({ ...step(id, ...sources), group: 'Imported' });
  const pairs = Array.from({ length: 9 }, (_, index) => [grouped(`a${index}`, 'load'), grouped(`b${index}`, `a${index}`)]).flat();
  const steps = [step('load'), ...pairs, step('report', ...pairs.filter(({ id }) => id.startsWith('b')).map(({ id }) => id))];
  const placement = await placePipelineMap(mapScene(layoutPipelineMap({ steps, edges: [] }), mapGroups(steps)), frames(steps));
  const frame = placement.frames.get(mapGroupId('Imported'))!;
  expect(frame.width).toBeGreaterThan(frame.height);
  const x = (id: string) => placement.cards.get(id)!.x;
  expect(x('load')).toBeLessThan(frame.x);
  expect(x('report')).toBeGreaterThan(frame.x + frame.width - 1);
  for (let index = 0; index < 9; index += 1) expect(x(`a${index}`)).toBeLessThan(x(`b${index}`));
});
