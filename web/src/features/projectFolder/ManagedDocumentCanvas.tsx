import {
  BaseEdge, Handle, Position, ReactFlowProvider, getSmoothStepPath, useConnection, useReactFlow,
  type Edge, type EdgeProps, type Node, type NodeProps,
} from '@xyflow/react';
import { createContext, memo, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode, type Ref } from 'react';
import { studioAccessibleName, studioRunStatus } from '@/components/activity/studioVocabulary';
import { clearSpot, roundedPath, type Box, type Point } from '@/components/canvas/cardGeometry';
import type { PlacementGraph } from '@/components/canvas/graphPlacement';
import { placeGraph } from '@/components/canvas/layoutWorker';
import { WireRoutes, useWireRoute } from '@/components/canvas/wireRoutes';
import { StudioCanvas, type CanvasViewport } from '@/components/canvas/StudioCanvas';
import { CommandContextMenu } from '@/components/pipeline/CommandContextMenu';
import { useCarryTarget, type CarryKind } from '@/components/ui/carry';
import { Card, CardHead } from '@/components/ui/Card';
import { InlineEdit } from '@/components/ui/InlineEdit';
import { StatusMark, UnreadStatus } from '@/components/ui/StatusMark';
import { extendsSelection } from '@/features/pipeline/selection';
import type { LibraryItem } from '@/features/projectWindow/LibraryList';
import type { StudioCommand } from '@/features/projectWindow/studioCommands';
import type { PresentationPosition, StudioProjectWindowMapElement } from '@/generated/studioContracts';
import type { NameLine } from './inputName';

/** A role an element reads, or a product it gives; a declared input's card is its one output and has no row. */
export type CanvasPort = { id: string; name: string; direction: 'input' | 'output' };

export type CanvasNode = {
  id: string;
  selectionId: string;
  /** The shown name. */
  name: string;
  /** The name set out in lines, which the card shows in its place. */
  lines?: readonly NameLine[];
  glyph: ReactNode;
  /** Its rows: the roles it reads, then the products it gives. */
  ports?: readonly CanvasPort[];
  /** Whether the card itself is an output, as a declared input is. */
  source?: boolean;
  problem?: string;
  /** The element's planned status: a mapped element's is the summary of its requests'. */
  /** Its status in the plan, null while that is unread. */
  status?: StudioProjectWindowMapElement['status'] | null;
  /** The element's context menu. */
  menu?: () => readonly StudioCommand[];
  /** The name is being edited in place: `commit` takes the new text, `end` leaves the edit. */
  naming?: { commit(name: string): void; end(): void };
};

/** One end of a wire: a card, and the handle of its row; a declared input's card has no handle id. */
export type PortEnd = { node: string; handle: string | null };
/** Whether a wire from the dragged output would fit a role: refused ones say why when the Service does. */
export type Verdict = { fits: true } | { fits: false; reason?: string };

type ElementData = CanvasNode & { selected: boolean; connectable: boolean };

/** The verdict of the wire being dragged on role `handle` of card `node`; undefined while no wire is dragged. */
const Verdicts = createContext<(node: string, handle: string) => Verdict | undefined>(() => undefined);

const ElementCard = memo(function ElementCard({ id, data }: NodeProps<Node<ElementData>>) {
  const head = useRef<HTMLElement>(null);
  const verdictOf = useContext(Verdicts);
  const card = <Card selected={data.selected} className="text-sm" style={{ width: cardWidth(data), height: cardHeight(data) }}>
    <CardHead ref={head} className="relative flex min-w-0 items-center gap-1.5 px-2" style={{ height: headHeightOf(data) }}>
      <span aria-hidden="true" className="studio-card__glyph text-shell-muted [&>svg]:size-3.5">{data.glyph}</span>
      {data.naming ? <InlineEdit value={data.name} editing className="nodrag min-w-0 flex-1 font-medium"
        aria-label={studioAccessibleName('rename', data.name)}
        onEditingChange={(editing) => { if (!editing) data.naming?.end(); }}
        onCommit={(name) => { data.naming?.commit(name); }} />
        : data.lines?.length ? <span className="flex min-w-0 flex-1 flex-col whitespace-nowrap" style={{ lineHeight: `${lineHeight}px` }}>
          {data.lines.map((line, index) => <span key={index} className={line.context ? 'text-xs text-shell-muted' : 'font-medium'}>{line.text}</span>)}
        </span>
        : <span className="min-w-0 flex-1 whitespace-nowrap font-medium">{data.name}</span>}
      {data.problem ? <StatusMark status="cannot_run" label={data.problem} />
        : data.status === null ? <UnreadStatus /> : data.status && <StatusMark status={data.status} label={studioRunStatus(data.status)} />}
      {data.source && <Handle type="source" position={Position.Right} isConnectable={data.connectable} isConnectableEnd={false}
        aria-label={studioAccessibleName('port', data.name)} className="studio-analysis-handle nodrag" />}
    </CardHead>
    {data.ports?.map((port) => {
      const input = port.direction === 'input';
      const verdict = input ? verdictOf(id, port.id) : undefined;
      return <div key={`${port.direction} ${port.id}`} className="studio-analysis-port" data-direction={port.direction}
        data-verdict={verdict && (verdict.fits ? 'allowed' : 'refused')} style={{ height: rowHeight }}>
        <Handle id={port.id} type={input ? 'target' : 'source'} position={input ? Position.Left : Position.Right}
          isConnectable={data.connectable} isConnectableStart={!input} isConnectableEnd={input}
          aria-label={studioAccessibleName('port', port.name)} className="studio-analysis-handle nodrag" />
        <span>{port.name}</span>
        {verdict && !verdict.fits && verdict.reason && <span className="studio-analysis-port-reason" role="status">{verdict.reason}</span>}
      </div>;
    })}
  </Card>;
  return data.menu ? <CommandContextMenu commands={data.menu} trigger={card} focusAfter={() => head.current?.querySelector('input') ?? null} /> : card;
});

const nodeTypes = { element: ElementCard };
const headHeight = 34;
const lineHeight = 15;
const rowHeight = 22;
type Sized = Pick<CanvasNode, 'name' | 'lines' | 'ports'>;
/** The head holds one line of name, and grows by a line for each further line of a name set out in lines. */
const headHeightOf = ({ lines }: Pick<CanvasNode, 'lines'>) => headHeight + Math.max(0, (lines?.length ?? 0) - 1) * lineHeight;
const cardHeight = (item: Sized) => headHeightOf(item) + (item.ports?.length ?? 0) * rowHeight;
/** Wide enough for the glyph, each line of the name and a problem mark, and for each row's name, so no name is ever cut. */
const cardWidth = ({ name, lines, ports }: Sized) => Math.max(150,
  ...lines?.length ? lines.map((line) => 56 + line.text.length * (line.context ? 7 : 8)) : [56 + name.length * 8],
  ...(ports ?? []).map((port) => 32 + port.name.length * 7));
/** The space kept between cards, wide enough for a wire to pass between them clear of both. */
const cardGap = 40;
const gaps = { column: 48, card: 24 };
/** A card's port for the wires that leave the card itself, as a declared input's do. */
const cardPort = 'card';
const rowPort = (direction: CanvasPort['direction'], id: string) => `${direction} ${id}`;

/** What the canvas's placement reads: each card's size and ports, and the wires between them. */
function placementGraph(items: readonly CanvasNode[], connections: readonly Edge[]): PlacementGraph {
  return {
    cards: items.map((item) => {
      const head = headHeightOf(item);
      return {
        id: item.id, width: cardWidth(item), height: cardHeight(item),
        ports: [
          ...item.source ? [{ id: cardPort, side: 'right' as const, offset: head / 2 }] : [],
          ...(item.ports ?? []).map((port, index) => ({
            id: rowPort(port.direction, port.id), side: port.direction === 'input' ? 'left' as const : 'right' as const,
            offset: head + index * rowHeight + rowHeight / 2,
          })),
        ],
      };
    }),
    wires: connections.map(({ source, sourceHandle, target, targetHandle }) => ({
      source: { card: source, port: sourceHandle ? rowPort('output', sourceHandle) : cardPort },
      target: { card: target, port: rowPort('input', targetHandle ?? '') },
    })),
    gaps,
  };
}

/**
 * Where each card is drawn: a card the user placed where they placed it, the others where the placement put them. The
 * cards are laid out once for each change of their sizes, ports or wires, and their places read again when a placed
 * card moves; until a placement arrives, what was drawn stays where it was, and a card with no place yet is not drawn.
 */
function usePlacement(items: readonly CanvasNode[], connections: readonly Edge[], positions: CanvasProps['positions']) {
  const graph = placementGraph(items, connections);
  const request = JSON.stringify({ ...graph, cards: graph.cards.map((card) => positions?.[card.id] ? { ...card, fixed: positions[card.id] } : card) });
  const [placed, setPlaced] = useState<ReadonlyMap<string, Point>>(new Map());
  useEffect(() => {
    let current = true;
    void placeGraph(JSON.parse(request) as PlacementGraph).then((at) => { if (current) setPlaced(at); });
    return () => { current = false; };
  }, [request]);
  return useCallback((id: string): Point | undefined => positions?.[id] ?? placed.get(id), [positions, placed]);
}
const wiring = { clearance: 10, bend: 40 };
const wireGap = 5;

type WireData = { cards: readonly Box[] };

/** A wire leaving its source's port on the right and entering its target's port on the left, around the cards where they leave room. */
const Wire = memo(function Wire({ id, sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition, style, markerEnd,
  interactionWidth }: EdgeProps<Edge<WireData>>) {
  const points = useWireRoute(id);
  const path = useMemo(() => points ? roundedPath(points)
    : getSmoothStepPath({ sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition, borderRadius: 6 })[0],
  [points, sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition]);
  return <BaseEdge id={id} path={path} style={style} markerEnd={markerEnd} interactionWidth={interactionWidth} />;
});

const edgeTypes = { wire: Wire };

type CanvasProps = {
  /** The selected items' selection ids. */
  selectedIds: readonly string[];
  /** Selects an item, or with `extend` toggles it among the selected items; null clears the selection. */
  onSelect: (id: string | null, extend?: boolean) => void;
  items: readonly CanvasNode[];
  /** The wires, from a card's output handle to a card's role handle. */
  connections: readonly Edge[];
  positions?: Record<string, PresentationPosition>;
  openAt?: (point: PresentationPosition) => void;
  rememberPoint?: (point: PresentationPosition | null) => void;
  placing?: boolean;
  viewportRef?: Ref<CanvasViewport>;
  /** An armed reference pick over the items' selection ids: an accepted item fills the reference when clicked. */
  pick?: { accepts(id: string): boolean; choose(id: string): void } | null;
  /** A library drag of this kind is drawn where it would be placed, and placed where it is dropped. */
  drop?: { kind: CarryKind<LibraryItem>; place(id: string, point: PresentationPosition): void };
  /** Cards are moved by dragging, and stored where they are dropped. */
  move?: (positions: Record<string, PresentationPosition>) => void;
  /** Wires are drawn by dragging from an output to a role that fits it. */
  connect?: { verdict(from: PortEnd, to: PortEnd): Verdict; make(from: PortEnd, to: PortEnd): void };
};

const everyWire = () => true;

export function ManagedDocumentCanvas(props: CanvasProps) {
  return <ReactFlowProvider><WireRoutes wiring={wiring} gap={wireGap} routes={everyWire}><Canvas {...props} /></WireRoutes></ReactFlowProvider>;
}

/** The id of the card a library drag draws where it would be placed. */
const carriedNode = 'carried:library';
const multiSelectionKeys = ['Meta', 'Control', 'Shift'];
const dragged = (connection: { inProgress: boolean; fromNode?: { id: string } | null; fromHandle?: { id?: string | null } | null }) =>
  connection.inProgress && connection.fromNode ? JSON.stringify([connection.fromNode.id, connection.fromHandle?.id ?? null]) : '';

function Canvas({ items, connections, positions, selectedIds, onSelect, openAt, rememberPoint, placing, viewportRef, pick, drop, move, connect }: CanvasProps) {
  const { screenToFlowPosition, getInternalNode } = useReactFlow();
  // A selection change carries no modifiers; the gesture that made it records them.
  const extend = useRef(false);
  const surface = useRef<HTMLDivElement>(null);
  const carried = useCarryTarget(surface, drop?.kind, { drop: (item, at) => drop?.place(item.id, landing(item.name, at)) });
  /** The cards being dragged, drawn where the pointer has them until they are dropped. */
  const [moving, setMoving] = useState<ReadonlyMap<string, PresentationPosition>>(new Map());
  const placeOf = usePlacement(items, connections, positions);
  const { nodes, edges, cards, whole } = useMemo(() => {
    const drawn = items.flatMap((item) => {
      const at = placeOf(item.id);
      return at ? [{ item, at }] : [];
    });
    const shown = new Set(drawn.map(({ item }) => item.id));
    const edges = connections.filter(({ source, target }) => shown.has(source) && shown.has(target));
    const cards = drawn.map(({ item, at }): Box => ({ ...at, width: cardWidth(item), height: cardHeight(item) }));
    const nodes = drawn.map(({ item, at }): Node<ElementData> => ({
      id: item.id, type: 'element', ariaLabel: studioAccessibleName('select', item.name),
      // React Flow hides a node it has no size for; a hidden card would drop the focus of a name being edited in it.
      initialWidth: cardWidth(item), initialHeight: cardHeight(item),
      data: { ...item, selected: false, connectable: false },
      position: at,
    }));
    return { nodes, edges, cards, whole: drawn.length === items.length };
  }, [items, connections, placeOf]);
  const from = useConnection(dragged);
  const verdictOf = useCallback((node: string, handle: string): Verdict | undefined => {
    if (!from || !connect) return undefined;
    const [fromNode, fromHandle] = JSON.parse(from) as [string, string | null];
    return connect.verdict({ node: fromNode, handle: fromHandle }, { node, handle });
  }, [from, connect]);
  // A node given without its measured size loses its handles until React Flow measures it again, and a second change
  // that lands before that measurement leaves it unmeasured, so its edges are never drawn.
  const shownNodes = useMemo(() => nodes.map((node) => ({
    ...node, measured: getInternalNode(node.id)?.measured, selected: !pick && selectedIds.includes(node.data.selectionId),
    ...moving.has(node.id) && { position: moving.get(node.id)!, dragging: true },
    data: { ...node.data, selected: !pick && selectedIds.includes(node.data.selectionId), connectable: !pick && !!connect },
    ...pick && {
      selectable: false,
      domAttributes: { 'data-pick': pick.accepts(node.data.selectionId) ? 'allowed' : 'refused' } as Node['domAttributes'],
    },
  })), [nodes, selectedIds, pick, getInternalNode, moving, connect]);
  /** Where a dropped card named `name` lands for a drop at screen point `at`: there, or the nearest clear place in its column. */
  function landing(name: string, at: Point) {
    return clearSpot({ ...screenToFlowPosition(at), width: cardWidth({ name }), height: headHeight }, cards, cardGap);
  }
  const carriedAt = carried && landing(carried.value.name, carried.at);
  const drawnNodes = carried && carriedAt ? [...shownNodes, {
    id: carriedNode, type: 'element', position: carriedAt, className: 'studio-carried', selectable: false, draggable: false,
    focusable: false, initialWidth: cardWidth({ name: carried.value.name }), initialHeight: headHeight,
    data: { id: carriedNode, selectionId: carriedNode, name: carried.value.name, glyph: carried.value.glyph, selected: false, connectable: false },
  } satisfies Node<ElementData>] : shownNodes;
  const shownEdges = useMemo(() => edges.map((edge) => ({
    ...edge, type: 'wire', data: { cards }, selected: selectedIds.includes(edge.id),
  })), [edges, cards, selectedIds]);
  const end = (node: string, handle: string | null | undefined): PortEnd => ({ node, handle: handle ?? null });
  return <Verdicts.Provider value={verdictOf}><div ref={surface} className="h-full min-h-0"
    onPointerDownCapture={(event) => { extend.current = extendsSelection(event); }}
    onKeyDownCapture={(event) => { extend.current = extendsSelection(event); }}
    onPointerMove={(event) => {
      if (openAt) rememberPoint?.(screenToFlowPosition({ x: event.clientX, y: event.clientY }));
    }}
    onPointerLeave={() => rememberPoint?.(null)}
    onDoubleClick={(event) => {
      if (openAt && event.target instanceof Element && event.target.classList.contains('react-flow__pane')) {
        openAt(screenToFlowPosition({ x: event.clientX, y: event.clientY }));
      }
    }}>
    <StudioCanvas nodes={drawnNodes} nodeTypes={nodeTypes} edges={shownEdges} edgeTypes={edgeTypes} refit="always" fitReady={whole}
      lockAutoFit={placing || !!carried || moving.size > 0} viewportRef={viewportRef}
      zoomOnDoubleClick={!openAt} multiSelectionKeyCode={multiSelectionKeys}
      nodesDraggable={!pick && !!move} nodesConnectable={!pick && !!connect}
      isValidConnection={(wire) => !!connect?.verdict(end(wire.source, wire.sourceHandle), end(wire.target, wire.targetHandle)).fits}
      onConnect={(wire) => connect?.make(end(wire.source, wire.sourceHandle), end(wire.target, wire.targetHandle))}
      onNodeClick={pick ? (_, node) => {
        const id = nodes.find((item) => item.id === node.id)?.data.selectionId;
        if (id !== undefined && pick.accepts(id)) pick.choose(id);
      } : undefined}
      onNodeDragStop={(_, _node, dropped) => {
        const placed = Object.fromEntries(dropped.flatMap(({ id }) => {
          const at = moving.get(id);
          return at ? [[id, { x: Math.round(at.x), y: Math.round(at.y) }]] : [];
        }));
        setMoving(new Map());
        if (Object.keys(placed).length) move?.(placed);
      }}
      onNodesChange={(changes) => {
        const moved = changes.flatMap((change) => change.type === 'position' && change.position ? [[change.id, change.position] as const] : []);
        if (moved.length) setMoving((now) => new Map([...now, ...moved]));
        // An extending gesture toggles the one node it reaches; a plain one selects the node it reaches.
        const change = changes.find((item) => item.type === 'select' && (extend.current || item.selected));
        const node = change?.type === 'select' ? nodes.find(({ id }) => id === change.id) : undefined;
        if (node) onSelect(node.data.selectionId, extend.current);
      }}
      onEdgesChange={(changes) => {
        const change = changes.find((item) => item.type === 'select' && item.selected);
        if (change?.type === 'select') onSelect(change.id);
      }}
      onPaneClick={() => onSelect(null)} />
  </div></Verdicts.Provider>;
}
