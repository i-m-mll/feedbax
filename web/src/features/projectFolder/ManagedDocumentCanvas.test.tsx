// @vitest-environment jsdom

import { act, cleanup, render } from '@testing-library/react';
import type { Edge } from '@xyflow/react';
import type { ElkNode } from 'elkjs/lib/elk-api.js';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { graphPlacer, type Layouter } from '@/components/canvas/graphPlacement';
import type { PresentationPosition } from '@/generated/studioContracts';
import { ManagedDocumentCanvas, type CanvasNode } from './ManagedDocumentCanvas';

/** ELK replaced by a layouter that counts its layouts and sets the cards in a row. */
const layouts = { count: 0 };
const counting: Layouter = {
  layout: (async (graph: ElkNode) => {
    layouts.count += 1;
    return { ...graph, children: graph.children?.map((card, index) => ({ ...card, x: index * 300, y: 0 })) };
  }) as Layouter['layout'],
};
let place = graphPlacer(() => counting);
vi.mock('@/components/canvas/layoutWorker', () => ({ placeGraph: (graph: Parameters<typeof place>[0]) => place(graph) }));

beforeEach(() => {
  layouts.count = 0;
  place = graphPlacer(() => counting);
  vi.stubGlobal('ResizeObserver', class {
    observe() {}
    unobserve() {}
    disconnect() {}
  });
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

/** A declared input feeding a chain of `size - 1` operations, each reading the one before. */
function chain(size: number) {
  const items: CanvasNode[] = [
    { id: 'input', selectionId: 'input', name: 'Responses', glyph: null, source: true },
    ...Array.from({ length: size - 1 }, (_, index): CanvasNode => ({
      id: `op${index}`, selectionId: `op${index}`, name: `Operation ${index}`, glyph: null,
      ports: [{ id: 'data', name: 'Data', direction: 'input' }, { id: 'out', name: 'Result', direction: 'output' }],
    })),
  ];
  const connections: Edge[] = items.slice(1).map((item, index) => ({
    id: item.id, target: item.id, targetHandle: 'data',
    ...index === 0 ? { source: 'input' } : { source: `op${index - 1}`, sourceHandle: 'out' },
  }));
  return { items, connections };
}

type Shown = { items: CanvasNode[]; connections: Edge[]; selected?: string[]; positions?: Record<string, PresentationPosition> };

function canvas({ items, connections, selected = [], positions }: Shown) {
  // The Analyze workspace builds its cards and wires afresh on each render.
  return <div style={{ width: 800, height: 600 }}>
    <ManagedDocumentCanvas items={items.map((item) => ({ ...item }))} connections={connections.map((wire) => ({ ...wire }))}
      selectedIds={selected} onSelect={() => {}} positions={positions && { ...positions }} move={() => {}} />
  </div>;
}

const settle = () => act(async () => { await new Promise((resolve) => setTimeout(resolve, 0)); });

it.each([4, 60])('lays out a graph of %i cards once per edit, and not for a selection or a moved card', async (size) => {
  const graph = chain(size);
  const view = render(canvas(graph));
  await settle();
  expect(layouts.count).toBe(1);
  expect(view.container.querySelectorAll('.react-flow__node')).toHaveLength(size);

  view.rerender(canvas({ ...graph, selected: ['op0'] }));
  view.rerender(canvas({ ...graph, selected: ['op0', 'op1'] }));
  await settle();
  expect(layouts.count).toBe(1);

  view.rerender(canvas({ ...graph, positions: { op1: { x: 40, y: 500 } } }));
  await settle();
  expect(layouts.count).toBe(1);

  const added: CanvasNode = { id: 'extra', selectionId: 'extra', name: 'Extra', glyph: null, ports: [{ id: 'data', name: 'Data', direction: 'input' }] };
  const edited = {
    items: [...graph.items, added],
    connections: [...graph.connections, { id: 'extra', source: 'input', target: 'extra', targetHandle: 'data' }],
    positions: { op1: { x: 40, y: 500 } },
  };
  view.rerender(canvas(edited));
  await settle();
  expect(layouts.count).toBe(2);
  expect(view.container.querySelectorAll('.react-flow__node')).toHaveLength(size + 1);
});
