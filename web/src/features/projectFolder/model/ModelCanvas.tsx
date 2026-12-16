import {
  Background, BaseEdge, ConnectionMode, EdgeLabelRenderer, Handle, Position, ReactFlowProvider,
  getSmoothStepPath, useConnection, useReactFlow, useStore, useStoreApi, useUpdateNodeInternals,
  type Edge, type EdgeProps, type Node, type NodeProps, type OnConnectStart, type OnSelectionChangeParams,
} from '@xyflow/react';
import {
  createContext, memo, useCallback, useContext, useEffect, useId, useImperativeHandle, useLayoutEffect, useRef, useState,
  type MouseEvent as ReactMouseEvent, type ReactNode, type Ref,
} from 'react';
import { Lock, Unlock, ChevronsDownUp, Type, Workflow } from 'lucide-react';
import { appTip } from '@window-shell/browser/tooltip';
import { FieldProblem } from '@/components/ui/FieldProblem';
import { studioAccessibleName, studioName } from '@/components/activity/studioVocabulary';
import { CanvasStrip } from '@/components/canvas/CanvasStrip';
import { directRoute, roundedPath, route, type Heading } from '@/components/canvas/cardGeometry';
import { WireRoutes, useWireRoute } from '@/components/canvas/wireRoutes';
import type { PlacementCard } from '@/components/canvas/graphPlacement';
import { StudioCanvas, type CanvasViewport, type CanvasViewportCommand } from '@/components/canvas/StudioCanvas';
import type { ModelAddress, ModelPosition } from '@/generated/studioContracts';
import { commandAttributes, type StudioCommand } from '@/features/projectWindow/studioCommands';
import { Button, IconButton } from '@/components/ui/Button';
import { Card as SurfaceCard, CardHead } from '@/components/ui/Card';
import { SecondaryText, secondaryTip } from '@/components/ui/RowText';
import { primaryText } from '@/components/ui/styles';
import { CarryChip, carry, carryKind, useCarryTarget, type CarryKind } from '@/components/ui/carry';
import type { Point } from '@/components/ui/pointerPress';
import type { LibraryItem } from '@/features/projectWindow/LibraryList';
import { ChangeMark, type ChangeMarkProps } from '@/components/ui/ChangeMark';
import { TextField } from '@/components/ui/TextField';
import { portId, portTypeLabel, portTypeName, type Port } from './modelGraph';
import type { ModelLocation } from '@/features/projectWindow/elementSelection';
import { helpAttributes, type HelpId } from '@/help/studioHelp';
import './modelCanvas.css';
import { StudioName, studioTip } from '@/help/StudioName';

export type ModelCardData = {
  address: ModelAddress;
  name: string;
  ports: readonly Port[];
  flipped?: boolean;
  collapsed?: boolean;
  stacked?: boolean;
  locked: boolean;
  physicalConnections: boolean;
  selected?: boolean;
  holdsSelection?: boolean;
  problem?: string;
  /** What the shown document or value removed, drawn where it was: it cannot be wired to or edited. */
  ghost?: boolean;
  change?: ChangeMarkProps;
  /** The marks of the ports whose connection changed, by port id. */
  portChanges?: ReadonlyMap<string, ChangeMarkProps>;
  pickPort?: (port: Port) => void;
  canPick?: (port: Port) => boolean;
  cancelPick?: () => void;
  /**
   * Whether each input is offered to the connection being drawn, by port id; `note` is why it is not, or the Problem the
   * offered wire is stored with.
   */
  portVerdicts?: ReadonlyMap<string, { offered: boolean; note?: string }>;
  /** Previews the connection being drawn ending at `port`, or at none. */
  previewPort?: (port: Port | undefined) => void;
  portProblems?: ReadonlyMap<string, string>;
  /** The side each connected physical port is drawn on, by port id, which Flip does not change. */
  portSides?: ReadonlyMap<string, 'left' | 'right'>;
  onPort(port: Port): void;
  keyboardConnect(port: Port): void;
  enter?: () => void;
  rename?: (name: string) => void;
  renaming?: boolean;
  endRename?: () => void;
  /** The type's short name and headline value, or a composite's kind, shown at the header's right. */
  headline?: string;
  /** The help its header shows: its type's. */
  help?: HelpId;
  /** Opens, at the empty handle, the list of signals outside that can be brought in as a new port. */
  addPort?: (anchor: DOMRect) => void;
  /** Writes an Objective term on `port`, for a port a term can read. */
  addTerm?: (port: Port) => ((anchor: DOMRect) => void) | undefined;
  /** Whether a term was just written on `port`; its Objective mark shows the add, then `endTermAdded` runs. */
  termAdded?: (port: Port) => boolean;
  endTermAdded?: () => void;
};
export type ModelCard = Node<ModelCardData, 'modelCard'>;
export type ModelEdgeData = {
  address: ModelAddress;
  selected?: boolean;
  waypoints?: readonly ModelPosition[];
  attachments?: readonly {
    id: string; label: string; description: string; mark: string; delay: boolean; select(): void; drag?: ModelLocation;
    /**
     * The output whose signal a delay's Initial reads at the trial's start: its card and handle, and its name, which a stub
     * under the delay's square shows whenever the line from the output is not `drawn`.
     */
    initial?: { card: string; handle: string; name: string; drawn: boolean };
    ghost?: boolean; change?: ChangeMarkProps;
  }[];
  ghost?: boolean;
  change?: ChangeMarkProps;
  bundleCount?: number;
  moveWaypoint?: (index: number, point: ModelPosition) => void;
  problem?: string;
};
export type ModelEdge = Edge<ModelEdgeData, 'signal' | 'physical'>;
type WireAttachment = NonNullable<ModelEdgeData['attachments']>[number];

/** An attachment carried from the wire it is on. */
type CarriedAttachment = { wire: string; attachment: WireAttachment };
const attachmentCarry = carryKind<CarriedAttachment>('attachment');

/** The glyph of each port mark, distinct from every attachment's mark. */
const portMarks: Record<NonNullable<Port['mark']>, string> = { task: '▥', objective: '◎', intervention: '◇' };

/** What a Library item dropped would make: its card, and the wires into and out of it when it splits a wire. */
export type LibraryPreview = { cards: ModelCard[]; wires: ModelEdge[] };

/**
 * Inputs are on the left and outputs on the right; of several physical ports the first is on the left, as an element
 * that joins two others is drawn between them. Flip swaps the sides.
 */
function side(port: Port, ports: readonly Port[], flipped: boolean) {
  const physical = ports.filter((each) => each.direction === 'physical');
  const left = port.direction === 'physical' ? physical.length > 1 && physical[0] === port : port.direction === 'input';
  return left !== flipped ? Position.Left : Position.Right;
}

const HandleUpdates = createContext<(id: string) => void>(() => {
  throw new Error('Model cards require a handle update queue');
});

function ModelHandleUpdates({ children }: { children: ReactNode }) {
  const updateNodeInternals = useUpdateNodeInternals();
  const pendingHandles = useRef(new Set<string>());
  const updateHandles = useCallback((id: string) => {
    const pending = pendingHandles.current;
    if (!pending.size) queueMicrotask(() => {
      if (!pending.size) return;
      const ids = [...pending];
      pending.clear();
      updateNodeInternals(ids);
    });
    pending.add(id);
  }, [updateNodeInternals]);
  useEffect(() => () => pendingHandles.current.clear(), []);
  return <HandleUpdates.Provider value={updateHandles}>{children}</HandleUpdates.Provider>;
}

const Card = memo(function Card({ id, data }: NodeProps<ModelCard>) {
  const update = useContext(HandleUpdates);
  const nameId = useId();
  const input = useRef<HTMLInputElement>(null);
  const ports = data.ports.map((port) => {
    const key = portId(port);
    const offer = data.portVerdicts?.get(key);
    const reason = offer?.note;
    const available = data.canPick?.(port);
    const problem = data.portProblems?.get(key);
    const verdict = offer ? offer.offered ? reason ? 'marked' : 'allowed' : 'refused'
      : available ? 'allowed' : available === false ? 'refused' : undefined;
    return { port, key, reason, available, problem, verdict };
  });
  const geometry = JSON.stringify([!!data.collapsed, !!data.flipped, [...data.portSides ?? []], ports.map(({ port, key, verdict, problem }) =>
    [key, port.name, port.mark, !!data.termAdded?.(port), verdict === 'allowed' || verdict === 'marked', !!problem])]);
  useEffect(() => { update(id); }, [id, update, geometry]);
  useEffect(() => { if (data.renaming) input.current?.select(); }, [data.renaming]);
  return <SurfaceCard as="article" className="studio-model-card" data-stacked={data.stacked} selected={data.selected}
    data-ghost={data.ghost || undefined}
    data-holds-selection={data.holdsSelection} data-boundary={data.address.element.kind === 'inputs' || data.address.element.kind === 'outputs'}
    aria-labelledby={nameId}>
    <CardHead as="header" className="studio-model-card-header" {...data.headline ? secondaryTip : undefined}
      {...helpAttributes(data.help)}>
      <strong id={nameId} className={data.renaming ? 'sr-only' : primaryText}>{data.name}</strong>
      {data.renaming && <form className="nodrag min-w-0 flex-1" onSubmit={(event) => {
        event.preventDefault();
        const name = input.current?.value.trim();
        if (name) data.rename?.(name);
      }}>
        <TextField ref={input} autoFocus defaultValue={data.name} aria-label={studioName('name')}
          onBlur={data.endRename} onKeyDown={(event) => {
            if (event.key === 'Escape') { event.stopPropagation(); data.endRename?.(); }
          }} />
      </form>}
      {data.headline && <SecondaryText>{data.headline}</SecondaryText>}
      {data.problem && <FieldProblem reason={data.problem} />}
      {data.change && <ChangeMark className="nodrag nopan" {...data.change} />}
    </CardHead>
    {ports.map(({ port, key, reason, available, problem, verdict }) => {
      const change = data.portChanges?.get(key);
      const facing = data.portSides?.get(key);
      const location = facing ? facing === 'left' ? Position.Left : Position.Right : side(port, data.ports, Boolean(data.flipped));
      const physical = port.direction === 'physical';
      const interactive = !data.locked && !data.canPick;
      const connectable = interactive && (!physical || data.physicalConnections);
      const addTerm = data.collapsed || data.canPick ? undefined : data.addTerm?.(port);
      const typeName = portTypeName(port);
      const added = !!data.termAdded?.(port);
      return <div key={key} className="studio-model-port" data-collapsed={data.collapsed}
        data-direction={port.direction} data-side={location} data-hollow={!!port.taskSignal || !!port.growing}
        data-verdict={verdict}>
        <Handle id={key} type={port.direction === 'input' ? 'target' : 'source'}
          position={location} isConnectable={connectable} isConnectableStart={connectable} isConnectableEnd={connectable}
          role="button" tabIndex={data.collapsed ? -1 : 0}
          aria-disabled={!interactive && !available}
          aria-description={[studioName(port.direction), portTypeLabel(port), reason ?? problem].filter(Boolean).join(' · ')}
          aria-label={studioAccessibleName('port', port.name)} data-model-port className="nodrag" style={{ pointerEvents: 'auto' }}
          onFocus={available ? () => data.previewPort?.(port) : undefined}
          onBlur={data.canPick ? () => data.previewPort?.(undefined) : undefined} onClick={(event) => {
            event.stopPropagation();
            if (available) data.pickPort?.(port);
            else if (!data.canPick) data.onPort(port);
          }} onKeyDown={(event) => {
            if (data.canPick && ['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'].includes(event.key)) {
              event.preventDefault();
              event.stopPropagation();
              const canvas = event.currentTarget.closest('.studio-model-surface');
              const ports = [...(canvas?.querySelectorAll<HTMLElement>('[data-model-port]') ?? [])];
              const start = ports.indexOf(event.currentTarget);
              const direction = event.key === 'ArrowUp' || event.key === 'ArrowLeft' ? -1 : 1;
              for (let offset = 1; offset < ports.length; offset += 1) {
                const candidate = ports[(start + direction * offset + ports.length) % ports.length];
                if (candidate.getAttribute('aria-disabled') === 'false' && candidate.tabIndex >= 0) {
                  candidate.focus();
                  break;
                }
              }
              return;
            }
            if (data.canPick && event.key === 'Escape') {
              event.preventDefault();
              data.cancelPick?.();
              event.stopPropagation();
              return;
            }
            if (event.key !== 'Enter' && event.key !== ' ') return;
            event.preventDefault();
            event.stopPropagation();
            if (available) data.pickPort?.(port);
            else if (!data.canPick && port.direction === 'output') data.keyboardConnect(port);
            else if (!data.canPick) data.onPort(port);
          }} data-physical={physical} />
        {!data.collapsed && <span className="studio-model-port-line">
          {!port.unnamed && <span data-port-name {...helpAttributes(port.help)}>{port.name}</span>}
          {(port.mark || added) && <span role="img" aria-label={studioName(port.mark ?? 'objective')}
            className="studio-model-port-mark" data-added={added || undefined}
            onAnimationEnd={added ? data.endTermAdded : undefined}
            {...studioTip(port.mark ?? 'objective')}>{portMarks[port.mark ?? 'objective']}</span>}
          {problem && <FieldProblem reason={problem} />}
          {change && <ChangeMark className="nodrag nopan" {...change} />}
          {(typeName || addTerm) && <span className="studio-model-port-hover">
            {typeName && <span className="studio-model-port-type">{typeName}</span>}
            {addTerm && <Button variant="bare" size="mark" className="studio-model-port-term nodrag nopan"
              aria-label={studioAccessibleName('addTerm', port.name)} {...studioTip('addTerm')}
              onClick={(event) => { event.stopPropagation(); addTerm(event.currentTarget.getBoundingClientRect()); }}>+</Button>}
          </span>}
        </span>}
        {!data.collapsed && reason && verdict === 'refused' && <span className="studio-model-port-reason" role="status">{reason}</span>}
      </div>;
    })}
    {data.addPort && !data.collapsed && <div className="studio-model-port" data-hollow="true" data-side={data.flipped ? 'left' : 'right'}>
      <Button variant="bare" size="content" aria-label={studioName('addPort')} aria-haspopup="menu"
        className={`nodrag react-flow__handle react-flow__handle-${data.flipped ? 'left' : 'right'}`}
        onClick={(event) => { event.stopPropagation(); data.addPort?.(event.currentTarget.getBoundingClientRect()); }} />
      <span><StudioName id="addPort" /></span>
    </div>}
  </SurfaceCard>;
});

/** The clearance a wire's label keeps from a card's edge: about half the label's height. */
const LABEL_CLEARANCE = 12;

/**
 * Where a wire's label sits so no card hides it: `mid` when no card covers it, else the point along the wire nearest its
 * middle that no card covers, or `mid` when cards cover the whole wire.
 */
/** Where a wire's attachments sit: `mid`, or the point of the wire nearest it that no card covers; `along` is its distance along the wire. */
function labelPlace(path: SVGPathElement, mid: ModelPosition,
  cards: readonly { x: number; y: number; width: number; height: number }[]): { point: ModelPosition; along: number } {
  const covered = ({ x, y }: ModelPosition) => cards.some((card) =>
    x > card.x - LABEL_CLEARANCE && x < card.x + card.width + LABEL_CLEARANCE &&
    y > card.y - LABEL_CLEARANCE && y < card.y + card.height + LABEL_CLEARANCE);
  const length = path.getTotalLength();
  const samples = Math.max(2, Math.ceil(length / 4));
  const free = !covered(mid);
  let best: { point: ModelPosition; along: number; distance: number } | undefined;
  for (let index = 0; index <= samples; index += 1) {
    const along = (length * index) / samples;
    const { x, y } = path.getPointAtLength(along);
    const distance = free ? Math.hypot(x - mid.x, y - mid.y) : Math.abs(along - length / 2);
    if ((free || !covered({ x, y })) && (!best || distance < best.distance)) best = { point: { x, y }, along, distance };
  }
  return { point: free || !best ? mid : best.point, along: best?.along ?? length / 2 };
}

const initialWiring = { clearance: 12, bend: 40 };

/** The point halfway along `points`. */
function middle(points: readonly ModelPosition[]): ModelPosition {
  const lengths = points.slice(1).map((b, index) => Math.abs(b.x - points[index].x) + Math.abs(b.y - points[index].y));
  let rest = lengths.reduce((sum, length) => sum + length, 0) / 2;
  for (const [index, length] of lengths.entries()) {
    if (rest <= length) {
      const a = points[index], b = points[index + 1], share = length ? rest / length : 0;
      return { x: a.x + (b.x - a.x) * share, y: a.y + (b.y - a.y) * share };
    }
    rest -= length;
  }
  return points.at(-1)!;
}

/** A wire through its waypoints: out of its source's side, through each in turn, and into its target's side. */
function waypointRoute(start: ModelPosition, exit: number, end: ModelPosition, entry: number, pivots: readonly ModelPosition[]) {
  const a = { x: start.x + exit * 16, y: start.y }, b = { x: end.x - entry * 16, y: end.y };
  const points = [start, a];
  for (const pivot of pivots) points.push({ x: points.at(-1)!.x, y: pivot.y }, pivot);
  points.push({ x: b.x, y: points.at(-1)!.y }, b, end);
  return points.filter((point, index) => index === 0 || point.x !== points[index - 1].x || point.y !== points[index - 1].y);
}

const Wire = memo(function Wire({ id, data, sourceX, sourceY, targetX, targetY,
  sourcePosition, targetPosition, markerEnd, type }: EdgeProps<ModelEdge>) {
  const { screenToFlowPosition } = useReactFlow();
  const [moving, setMoving] = useState<{ index: number; point: ModelPosition }>();
  const routed = useWireRoute(id);
  const start = { x: sourceX, y: sourceY }, end = { x: targetX, y: targetY };
  const waypoints = data?.waypoints?.map((point, index) => moving?.index === index ? moving.point : point);
  const points = waypoints?.length
    ? waypointRoute(start, sourcePosition === Position.Left ? -1 : 1, end, targetPosition === Position.Left ? 1 : -1, waypoints)
    : routed;
  const [path, labelX, labelY] = points ? [roundedPath(points), middle(points).x, middle(points).y]
    : getSmoothStepPath({ sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition, borderRadius: 6, offset: 16 });
  const physical = type === 'physical';
  const delayed = data?.attachments?.some((item) => item.delay);
  const labelled = !!(data?.attachments?.length || data?.bundleCount || data?.problem || data?.change);
  const pathRef = useRef<SVGPathElement>(null);
  const cards = useStoreApi<ModelCard, ModelEdge>();
  const [place, setPlace] = useState<{ point: ModelPosition; along: number }>();
  useLayoutEffect(() => {
    const measured = pathRef.current;
    if (!labelled || !measured) return setPlace(undefined);
    setPlace(labelPlace(measured, { x: labelX, y: labelY }, [...cards.getState().nodeLookup.values()].map((node) => ({
      ...node.internals.positionAbsolute, width: node.measured.width ?? 0, height: node.measured.height ?? 0,
    }))));
  }, [labelled, path, labelX, labelY, cards]);
  const mid = place?.point ?? { x: labelX, y: labelY };
  const initial = data?.attachments?.find((item) => item.initial?.drawn)?.initial;
  const initialFrom = useStore((state) => {
    const node = initial && state.nodeLookup.get(initial.card);
    const handle = node?.internals.handleBounds?.source?.find((bounds) => bounds.id === initial!.handle);
    if (!node || !handle) return undefined;
    const right = handle.position === Position.Right;
    return `${node.internals.positionAbsolute.x + handle.x + (right ? handle.width : 0)},${node.internals.positionAbsolute.y + handle.y + handle.height / 2},${right ? 1 : -1}`;
  });
  /** The Initial's line runs orthogonally around the cards from the output it reads to the foot of the Delay's square. */
  const initialPath = initialFrom && (() => {
    const [x, y, side] = initialFrom.split(',').map(Number);
    const foot = { x: mid.x, y: mid.y + 9 }, below = { x: mid.x - 12, y: mid.y + 20 };
    const boxes = [...cards.getState().nodeLookup.values()].map((node) => ({
      ...node.internals.positionAbsolute, width: node.measured.width ?? 0, height: node.measured.height ?? 0,
    }));
    const ends = { from: { x, y }, to: below, leaves: side as Heading, enters: 1 as const };
    const points = route(boxes, ends, initialWiring) ?? directRoute(ends, initialWiring);
    return roundedPath([...points, { x: foot.x, y: below.y }, foot]);
  })();
  /** Solid from the source to the delay's square, dashed from it to the target. */
  const dash = delayed && place
    ? `${place.along} 0 ${'5 3 '.repeat(Math.min(1000, Math.ceil((pathRef.current?.getTotalLength() ?? 0) / 8)))}` : undefined;
  return <>
    {(delayed || labelled) && <path d={path} ref={pathRef} visibility="hidden" aria-hidden="true" />}
    {initialPath && <path d={initialPath} data-delay-start className="studio-model-wire" fill="none" strokeWidth={1.3} strokeDasharray="5 3" aria-hidden="true" />}
    <BaseEdge id={id} path={path} markerEnd={markerEnd} className="studio-model-wire"
      style={{ strokeWidth: data?.selected || data?.bundleCount ? 3 : physical ? 2.4 : 1.3,
        strokeDasharray: data?.ghost ? '4 3' : delayed ? dash : undefined }} />
    {data?.attachments?.length || data?.bundleCount || data?.problem || data?.change || data?.selected && waypoints?.length ? <EdgeLabelRenderer>
      {data.selected && waypoints?.map((point, index) => <Button key={index} size="mark" aria-label={studioAccessibleName('waypoint', index + 1)}
        className="studio-model-waypoint nodrag nopan aspect-square" style={{ transform: `translate(-50%, -50%) translate(${point.x}px, ${point.y}px)` }}
        disabled={!data.moveWaypoint}
        onPointerDown={(event) => {
          event.stopPropagation();
          event.currentTarget.setPointerCapture(event.pointerId);
          setMoving({ index, point });
        }} onPointerMove={(event) => {
          if (moving?.index === index) setMoving({ index, point: screenToFlowPosition({ x: event.clientX, y: event.clientY }) });
        }} onPointerUp={(event) => {
          if (moving?.index !== index) return;
          event.stopPropagation();
          setMoving(undefined);
          data.moveWaypoint?.(index, screenToFlowPosition({ x: event.clientX, y: event.clientY }));
        }} onPointerCancel={() => setMoving(undefined)} />)}
      <div className="studio-model-attachments nodrag nopan" style={{ transform: `translate(-50%, -50%) translate(${mid.x}px, ${mid.y}px)` }}>
        {data.problem && <FieldProblem reason={data.problem} />}
        {data.bundleCount && <span className="rounded-row border border-shell-divider bg-shell-chrome px-1 text-xs">{data.bundleCount}</span>}
        {data.change && <ChangeMark {...data.change} />}
        {data.attachments?.map((attachment) => <span key={attachment.id} className={attachment.initial ? 'relative inline-flex' : 'contents'}>
          <Button size="mark" className={attachment.delay ? 'min-w-[1.5em] justify-center !rounded-none' : undefined}
            aria-label={studioAccessibleName('attachment', attachment.label)}
            aria-description={attachment.description} data-ghost={attachment.ghost || undefined}
            {...appTip(studioAccessibleName('attachment', attachment.label))}
            onPointerDown={attachment.drag ? (event) => carry(event, attachmentCarry, { wire: id, attachment }) : undefined}
            onClick={(event) => { event.stopPropagation(); attachment.select(); }}>{attachment.mark}</Button>
          {attachment.change && <ChangeMark {...attachment.change} />}
          {attachment.initial && !attachment.initial.drawn && <span className="studio-model-delay-start">{attachment.initial.name}</span>}
        </span>)}
      </div>
    </EdgeLabelRenderer> : null}
  </>;
});

const nodeTypes = { modelCard: Card };
const edgeTypes = { signal: Wire, physical: Wire };
const origin = { x: 32, y: 30, zoom: 0.85 };

type Props = {
  nodes: ModelCard[];
  edges: ModelEdge[];
  physical: boolean;
  locked: boolean;
  collapsed: boolean;
  canEdit: boolean;
  viewportRef: Ref<CanvasViewport>;
  lock: StudioCommand;
  collapse: StudioCommand;
  arrange: StudioCommand;
  /** The graph waits to be shown until its cards are measured and arranged. */
  arranging: boolean;
  /** Each card's measured size and ports, and the view's width over its height to a quarter, whenever one changes. */
  onMeasure(cards: ReadonlyMap<string, PlacementCard>, aspectRatio: number): void;
  /** Shows every port's type; without it a port shows its type while hovered or focused. */
  types: StudioCommand;
  typesShown: boolean;
  viewportCommands: readonly CanvasViewportCommand[];
  onCanvasPoint(point: ModelPosition | undefined): void;
  onSearch(point: ModelPosition): void;
  onNode(node: ModelCard, extend: boolean): void;
  onEdge(edge: ModelEdge): void;
  onClear(): void;
  onBox(nodes: ModelCard[]): void;
  onMove(nodes: ModelCard[]): void;
  onContext(event: ReactMouseEvent, address: ModelAddress, point: ModelPosition): void;
  onConnectStart: OnConnectStart;
  onConnect(source: string, sourceHandle: string | null, target: string, targetHandle: string | null): void;
  onConnectEnd(point: ModelPosition, valid: boolean, empty: boolean): void;
  /** The handle a pointer drawing a connection is over changed. */
  onConnectHover(node: string, handle: string | null): void;
  /** What a Library drag carries; without it the canvas takes none. */
  libraryCarry?: CarryKind<LibraryItem>;
  /** What dropping the Library item `type` at `point` would make, splitting `edge` when it is over one. */
  previewLibrary(type: string, point: ModelPosition, edge: ModelEdge | undefined, reversed: boolean): LibraryPreview | undefined;
  onLibraryDrop(type: string, point: ModelPosition, edge: ModelEdge | undefined, reversed: boolean): void;
  onAttachmentDrop(attachment: ModelLocation, edge: ModelEdge): void;
};

/** The clearance a wire keeps from every card, the cost of a bend in length, and the spacing of wires sharing a channel. */
const wiring = { clearance: 16, bend: 40 };
const wireGap = 6;
const routed = (edge: Edge) => !(edge as ModelEdge).data?.waypoints?.length;
const carriedCard = 'studio-carried';
const isCarried = (node: Node) => node.className === carriedCard;

export function ModelCanvas(props: Props) {
  return <ReactFlowProvider><ModelHandleUpdates><WireRoutes wiring={wiring} gap={wireGap} routes={routed} carried={isCarried}>
    <Canvas {...props} />
  </WireRoutes></ModelHandleUpdates></ReactFlowProvider>;
}

function Canvas({ nodes, edges, viewportRef, physical, locked, collapsed, canEdit, lock, collapse, arrange, arranging, onMeasure,
  types, typesShown, viewportCommands, onCanvasPoint,
  onSearch, onNode, onEdge, onClear, onBox, onMove, onContext, onConnect, onConnectStart, onConnectEnd, onConnectHover,
  libraryCarry, previewLibrary, onLibraryDrop, onAttachmentDrop }: Props) {
  const { screenToFlowPosition, setNodes, setEdges, getNode, getInternalNode } = useReactFlow<ModelCard, ModelEdge>();
  const viewport = useRef<CanvasViewport>(null);
  useImperativeHandle(viewportRef, () => ({
    fitView: () => viewport.current?.fitView(),
    zoomIn: () => viewport.current?.zoomIn(),
    zoomOut: () => viewport.current?.zoomOut(),
  }), []);
  const [initial] = useState(() => ({ nodes, edges }));
  const over = useConnection((connection) => connection.inProgress && connection.toHandle
    ? [connection.toHandle.nodeId, connection.toHandle.id ?? null] as const : undefined);
  const hovered = useRef(onConnectHover);
  hovered.current = onConnectHover;
  const [overNode, overHandle] = over ?? [];
  useEffect(() => { hovered.current(overNode ?? '', overHandle ?? null); }, [overNode, overHandle]);
  /** React Flow answers every new selection handler with the current selection, so the handler stays one function. */
  const boxing = useRef(false);
  const boxed = useRef(onBox);
  boxed.current = onBox;
  const boxChange = useCallback((selection: OnSelectionChangeParams) => {
    if (boxing.current) boxed.current(selection.nodes as ModelCard[]);
  }, []);
  const point = (event: { clientX: number; clientY: number }) => screenToFlowPosition({ x: event.clientX, y: event.clientY });
  const surface = useRef<HTMLDivElement>(null);
  /** The shown wire under the pointer at `at`; the wires a drag draws are not among them. */
  const wireAt = (at: Point) => {
    const id = document.elementFromPoint(at.x, at.y)?.closest('.react-flow__edge')?.getAttribute('data-id');
    return id ? edges.find((edge) => edge.id === id) : undefined;
  };
  const reversed = (edge: ModelEdge | undefined) =>
    !!edge && (getNode(edge.source)?.position.x ?? 0) > (getNode(edge.target)?.position.x ?? 0);
  const library = useCarryTarget(surface, libraryCarry, {
    drop: ({ id }, at) => {
      const edge = wireAt(at);
      onLibraryDrop(id, screenToFlowPosition(at), edge, reversed(edge));
    },
  });
  const attachment = useCarryTarget(surface, attachmentCarry, {
    takes: (_, at) => wireAt(at)?.type === 'signal',
    drop: ({ attachment: { drag } }, at) => {
      const edge = wireAt(at);
      if (drag && edge) onAttachmentDrop(drag, edge);
    },
  });
  const splitting = library && wireAt(library.at);
  const preview = library && previewLibrary(library.value.id, screenToFlowPosition(library.at), splitting, reversed(splitting));
  const split = preview?.wires.length ? splitting?.id : undefined;
  const receiving = attachment && wireAt(attachment.at);
  const drawnNodes = preview ? [...nodes, ...preview.cards.map((card) => ({ ...card, className: carriedCard }))] : nodes;
  const drawnEdges = !preview && !receiving ? edges : [...edges.map((edge): ModelEdge => {
    if (edge.id === split) return { ...edge, className: 'studio-carried-split' };
    if (!attachment || !receiving || !edge.data) return edge;
    const { wire, attachment: moved } = attachment.value;
    let list = edge.data.attachments ?? [];
    if (edge.id === wire) list = list.filter((item) => item.id !== moved.id);
    if (edge.id === receiving.id) list = [...list, { ...moved, drag: undefined }];
    return list === edge.data.attachments ? edge : { ...edge, data: { ...edge.data, attachments: list } };
  }), ...(preview?.wires.map((wire) => ({ ...wire, className: 'studio-carried', interactionWidth: 0, focusable: false, selectable: false })) ?? [])];
  /** The cards follow their props before the browser paints, so a card added by a gesture is drawn in the next frame. */
  useLayoutEffect(() => {
    setNodes((prior) => {
      const current = new Map(prior.map((node) => [node.id, node]));
      return drawnNodes.map((node) => {
        const live = current.get(node.id);
        if (!live) return node;
        return {
          ...node,
          measured: getInternalNode(node.id)?.measured,
          ...(live.dragging ? { position: live.position, dragging: true } : {}),
        };
      });
    });
  }, [drawnNodes, setNodes, getInternalNode]);
  useLayoutEffect(() => { setEdges(drawnEdges); }, [drawnEdges, setEdges]);
  const sizes = useStore(({ nodeLookup, width, height }) => JSON.stringify([
    width && height ? Math.round(width / height * 4) / 4 : 1,
    [...nodeLookup.values()].flatMap(({ id, measured, internals }): PlacementCard[] => !measured.width || !measured.height ? [] : [{
      id, width: measured.width, height: measured.height,
      ports: [...internals.handleBounds?.source ?? [], ...internals.handleBounds?.target ?? []].flatMap((handle) => handle.id
        ? [{ id: handle.id, side: handle.position === Position.Left ? 'left' : 'right', offset: handle.y + handle.height / 2 }] : []),
    }]),
  ]));
  const measured = useRef(onMeasure);
  measured.current = onMeasure;
  useLayoutEffect(() => {
    const [aspectRatio, cards] = JSON.parse(sizes) as [number, PlacementCard[]];
    measured.current(new Map(cards.map((card) => [card.id, card])), aspectRatio);
  }, [sizes]);
  return <CanvasStrip viewport={viewportCommands} tools={<>
    <IconButton label={collapse.label} icon={<ChevronsDownUp />} {...commandAttributes(collapse, 'right')} pressed={collapsed}
      disabled={!collapse.enabled} onClick={collapse.run} />
    <IconButton label={arrange.label} icon={<Workflow />} {...commandAttributes(arrange, 'right')}
      disabled={!arrange.enabled} onClick={arrange.run} />
    <IconButton label={lock.label} icon={locked ? <Lock /> : <Unlock />} {...commandAttributes(lock, 'right')} pressed={locked}
      disabled={!lock.enabled} onClick={lock.run} />
    <IconButton label={types.label} icon={<Type />} {...commandAttributes(types, 'right')} pressed={typesShown}
      onClick={types.run} />
  </>}>
    <div className="studio-model-surface" data-arranging={arranging || undefined} data-port-types={typesShown || undefined}
      onPointerMove={(event) => onCanvasPoint(point(event))}
      onPointerLeave={() => onCanvasPoint(undefined)}
      onDoubleClick={(event) => {
        if (event.target instanceof Element && event.target.classList.contains('react-flow__pane')) onSearch(point(event));
      }} ref={surface}>
      <StudioCanvas defaultNodes={initial.nodes} defaultEdges={initial.edges} nodeTypes={nodeTypes} edgeTypes={edgeTypes}
        viewportRef={viewport} fitReady={false} defaultViewport={origin} minZoom={0.06}
        zoomOnDoubleClick={false} nodesDraggable={canEdit && !locked} nodesConnectable={canEdit && !locked}
        connectionMode={physical ? ConnectionMode.Loose : ConnectionMode.Strict}
        multiSelectionKeyCode="Shift" selectionKeyCode="Shift"
        onSelectionStart={() => { boxing.current = true; }} onSelectionEnd={() => { boxing.current = false; }}
        onSelectionChange={boxChange}
        onNodeClick={(event, node) => onNode(node as ModelCard, event.shiftKey)}
        onNodeDoubleClick={(_, node) => (node as ModelCard).data.enter?.()}
        onNodeContextMenu={(event, node) => onContext(event, (node as ModelCard).data.address, point(event))}
        onEdgeClick={(_, edge) => onEdge(edge as ModelEdge)}
        onEdgeContextMenu={(event, edge) => { if (edge.data) onContext(event, (edge as ModelEdge).data!.address, point(event)); }}
        onPaneClick={onClear} onNodeDragStop={(_, _node, moved) => onMove(moved as ModelCard[])}
        onConnectStart={onConnectStart}
        onConnect={(connection) => onConnect(connection.source, connection.sourceHandle, connection.target, connection.targetHandle)}
        onConnectEnd={(event, connection) => {
          const pointer = 'changedTouches' in event ? event.changedTouches[0] : event;
          const target = document.elementFromPoint(pointer.clientX, pointer.clientY);
          onConnectEnd(point(pointer), connection.isValid === true, !!target?.classList.contains('react-flow__pane'));
        }}>
        {physical && <Background gap={16} size={1} />}
      </StudioCanvas>
      <CarryChip kind={attachmentCarry}>
        {({ attachment: carried }) => <Button size="mark" tabIndex={-1} aria-hidden="true">{carried.mark}</Button>}
      </CarryChip>
    </div>
  </CanvasStrip>;
}
