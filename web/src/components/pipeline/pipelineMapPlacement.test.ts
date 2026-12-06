import { expect, it } from 'vitest';
import type { PlanStepView } from '@/features/pipeline/planView';
import { layoutPipelineMap, mapAnchor, mapCardWidth } from './pipelineMapLayout';
import { mapEdgePath, type MapCardFrame } from './pipelineMapPlacement';
import { placePipelineMap } from './pipelineMapWorker';

function step(id: string, ...sources: string[]): PlanStepView {
  return {
    id, label: id, kind: 'evaluate', sweeps: [], runs: [],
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
  const placement = await placePipelineMap(layoutPipelineMap({ steps, edges: [] }), frames(steps));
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
  const cards = (await placePipelineMap(layout, withRow)).cards;
  const end = (shown: typeof edge) => mapEdgePath(shown, cards, withRow)!.split(' ').slice(-2).map(Number);
  const target = cards.get('evaluate')!;
  expect(end(edge)).toEqual([target.x + row.x, target.y + row.y]);
  expect(end({ ...edge, row: null })).toEqual([target.x, target.y + 20]);
});
