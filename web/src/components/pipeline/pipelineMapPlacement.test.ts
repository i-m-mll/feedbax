import { describe, expect, it } from 'vitest';
import ELK from 'elkjs/lib/elk.bundled.js';
import type { PlanStepView } from '@/features/pipeline/planView';
import { layoutPipelineMap, mapAnchor, type MapPoint } from './pipelineMapLayout';
import { everyGroup, mapGroupId, mapGroups, mapScene, withGroupsOpen } from './mapGroups';
import { mapPlacer, type MapCardFrame, type MapPlacement, type MapWireStyle } from './pipelineMapPlacement';
import everyGroupOpen from './fixtures/map-every-group-open.json';
import inputRows from './fixtures/map-input-rows.json';

/** A map captured from rlrmp3: its steps in the author's order, the groups drawn closed (every other open), and each card's drawn frame. */
interface Capture {
  steps: { id: string; group: string[]; inputs: { id: string; source: string; terms?: string[] }[] }[];
  collapsed: string[][];
  frames: Record<string, { width: number; height: number; anchors: Record<string, number[]> }>;
}

function loaded(capture: Capture, without?: string) {
  const steps: PlanStepView[] = capture.steps.filter(({ id }) => id !== without).map(({ id, group, inputs }) => ({
    id, label: id, kind: 'analyze', sweeps: [], runs: [], ...group.length && { group },
    inputs: inputs.map(({ id: input, source, terms }) => ({ id: input, sourceStepId: source, sourceLabel: source, ...terms && { subset: { terms } } })),
  }));
  const closed = new Set(capture.collapsed.map((path) => JSON.stringify(path)));
  const all = mapGroups(steps);
  const opened = withGroupsOpen(all, {}, everyGroup(all).map(({ path }) => [path, !closed.has(JSON.stringify(path))] as const));
  const scene = mapScene(layoutPipelineMap({ steps, edges: [] }), mapGroups(steps, [], opened));
  const frames = new Map<string, MapCardFrame>(Object.entries(capture.frames).map(([id, { width, height, anchors }]) => [id, {
    width, height, anchors: new Map(Object.entries(anchors).map(([anchor, [x, y]]) => [anchor, { x, y }])),
  }]));
  return { steps, scene, frames };
}

const elk = new ELK();
const captures = { 'every group open': everyGroupOpen, 'input rows and closed groups': inputRows } as Record<string, Capture>;
const styles: MapWireStyle[] = ['group', 'each'];

type Box = MapPoint & { width: number; height: number };
const boxes = ({ cards }: MapPlacement, frames: ReadonlyMap<string, MapCardFrame>) =>
  new Map([...cards].map(([id, at]): [string, Box] => [id, { ...at, width: frames.get(id)!.width, height: frames.get(id)!.height }]));
const near = (a: MapPoint, b: MapPoint) => Math.abs(a.x - b.x) < 1 && Math.abs(a.y - b.y) < 1;

describe.each(Object.entries(captures))('%s', (_, capture) => {
  describe.each(styles)('wires by %s', (style) => {
    const placed = (async () => {
      const { scene, frames } = loaded(capture);
      return { scene, frames, placement: await mapPlacer(() => elk)(scene, frames, style) };
    })();

    // Catches: a wire routed through a card, or routes read in a frame's coordinates rather than the map's.
    it('routes every wire from its source\'s port to its reader\'s, through no other card', async () => {
      const { frames, placement } = await placed;
      const cards = boxes(placement, frames);
      for (const wire of placement.wires.values()) {
        const { points } = wire;
        expect(points.length, wire.id).toBeGreaterThan(1);
        const port = (card: string, anchor: string) => {
          const at = cards.get(card)!, offset = frames.get(card)!.anchors.get(anchor)!;
          return { x: at.x + offset.x, y: at.y + offset.y };
        };
        if (cards.has(wire.from)) expect(near(points[0], port(wire.from, mapAnchor(wire.from, 'out'))), wire.id).toBe(true);
        if (cards.has(wire.to)) expect(near(points.at(-1)!, port(wire.to, mapAnchor(wire.to, 'in', wire.row ?? undefined))), wire.id).toBe(true);
        for (const [id, box] of cards) {
          if (id === wire.from || id === wire.to) continue;
          for (let index = 1; index < points.length; index += 1) {
            const a = points[index - 1], b = points[index];
            const through = Math.max(a.x, b.x) > box.x + 1 && Math.min(a.x, b.x) < box.x + box.width - 1 &&
              Math.max(a.y, b.y) > box.y + 1 && Math.min(a.y, b.y) < box.y + box.height - 1;
            expect(through, `${wire.id} through ${id}`).toBe(false);
          }
        }
      }
    });

    it('overlaps no two cards', async () => {
      const { frames, placement } = await placed;
      const cards = [...boxes(placement, frames)];
      for (const [index, [a, p]] of cards.entries()) {
        for (const [b, q] of cards.slice(index + 1)) {
          expect(p.x < q.x + q.width && q.x < p.x + p.width && p.y < q.y + q.height && q.y < p.y + p.height, `${a} and ${b}`).toBe(false);
        }
      }
    });

    it('puts a step in a later column than every step it reads in its group', async () => {
      const { scene, placement } = await placed;
      const group = new Map(capture.steps.map(({ id, group }) => [id, JSON.stringify(group)]));
      const inGroup = scene.edges.filter(({ from, to }) => group.has(from) && group.get(from) === group.get(to));
      expect(inGroup.length).toBeGreaterThan(0);
      for (const { from, to } of inGroup) expect(placement.cards.get(to)!.x, `${from} to ${to}`).toBeGreaterThan(placement.cards.get(from)!.x);
    });
  });
});

// Catches: the author's order lost to crossing minimisation, so that removing one step shuffles cards elsewhere.
it('reorders no card within its column when a step that nothing reads is removed', async () => {
  const capture = inputRows as Capture;
  const place = mapPlacer(() => elk);
  const columns = (placement: MapPlacement) => [...placement.cards];
  const { scene, frames } = loaded(capture);
  const before = new Map(columns(await place(scene, frames)));
  const read = new Set(capture.steps.flatMap(({ inputs }) => inputs.map(({ source }) => source)));
  const leaves = capture.steps.filter(({ id, inputs }) => !read.has(id) && inputs.length).filter((_, index) => index % 6 === 0);
  expect(leaves.length).toBe(7);
  for (const leaf of leaves) {
    const removed = loaded(capture, leaf.id);
    const after = columns(await place(removed.scene, removed.frames));
    for (const [a, p] of after) {
      for (const [b, q] of after) {
        const was = [before.get(a)!, before.get(b)!];
        const column = Math.abs(was[0].x - was[1].x) < 2 && Math.abs(p.x - q.x) < 2;
        if (column) expect((was[0].y - was[1].y) * (p.y - q.y) >= 0, `${a} and ${b} without ${leaf.id}`).toBe(true);
      }
    }
  }
});

// Catches: a layout that depends on more than its input, or an input seen again laid out again.
it('places the same input the same way, laying it out once', async () => {
  let calls = 0;
  const place = mapPlacer(() => ({ layout: (graph) => { calls += 1; return elk.layout(graph); } }));
  const first = loaded(inputRows as Capture), second = loaded(inputRows as Capture);
  const a = await place(first.scene, first.frames);
  const b = await place(second.scene, second.frames);
  expect(calls).toBe(1);
  expect(await mapPlacer(() => new ELK())(second.scene, second.frames)).toEqual(a);
  expect(b).toBe(a);
  expect(a.frames.has(mapGroupId(['Hold pilot']))).toBe(true);
});
