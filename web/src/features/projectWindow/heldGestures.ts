import { useEffect, useLayoutEffect, useReducer, useRef } from 'react';
import type { StudioSavedTrainKey } from '@/generated/studioContracts';

/**
 * The steps a gesture reads, by the part of each it needs: a step's compile in the saved revision (its runs), or its
 * check (its statuses).
 */
export interface Reads {
  readonly compiled?: readonly string[];
  readonly checked?: readonly string[];
}

/** Where a read stands: known, still to come, or failed, after which it cannot be known. */
export type ReadState = 'known' | 'pending' | 'failed';

/** Where the read of a step's part stands in the saved revision. */
export type ReadStates = (part: keyof Reads, step: string) => ReadState;

/**
 * How a gesture that reads `reads` is held: not at all once every read is known, until they are while any is to come,
 * and for good, so that it is dropped, when one has failed.
 */
export function readsHold(states: ReadStates, reads: Reads | undefined): 'wait' | 'never' | undefined {
  if (!reads) return undefined;
  const all = (['compiled', 'checked'] as const).flatMap((part) => (reads[part] ?? []).map((step) => states(part, step)));
  return all.includes('failed') ? 'never' : all.includes('pending') ? 'wait' : undefined;
}

/** What a held gesture resolves to when it runs: whether it applies then, what it reads, and what it does. */
export interface HeldTarget {
  readonly enabled: boolean;
  /** What it waits for: a gesture made on it, and those made after it, are held while a read is pending. */
  readonly reads?: Reads;
  /** Whether it also waits for a status that is not a step's, such as an attempt still to come. */
  readonly awaits?: boolean;
  perform(): void;
}

/** How a gesture on `target` is held now. */
function targetHold(target: HeldTarget | undefined) {
  return target?.awaits ? 'wait' : readsHold(gate.states, target?.reads);
}

/**
 * A held gesture. One made on a window command (by key, the palette or the window's menu) resolves to the window's
 * command of that id when it runs, acting on the selection it finds; one made on an object's own command (its button
 * or context menu) resolves to that object's command as bound while the gesture runs, and does nothing when no
 * mounted object binds it. An edit acts on what it was made on, through the state of the render it runs after; a
 * selection change waits for the edits made before it, and for nothing else.
 */
type Gesture =
  | {
    readonly kind: 'command';
    readonly id: string;
    readonly key: string;
    readonly window: boolean;
    /** The bindings made before the gesture. */
    readonly at: number;
    /** What each registered gesture context read when the gesture was made. */
    readonly context: readonly unknown[];
  }
  | { readonly kind: 'edit'; readonly target: HeldTarget }
  | { readonly kind: 'selection'; readonly target: HeldTarget };

/** Module state a command reads from the gesture that invokes it, such as the control and the input that made it. */
const contexts: { capture(): unknown; restore(value: unknown): void }[] = [];

/**
 * Registers state a command reads from the event that invoked it. A held gesture keeps what `capture` read when it was
 * made, and `restore` puts it back just before the gesture runs.
 */
export function gestureContext<T>(capture: () => T, restore: (value: T) => void) {
  contexts.push({ capture, restore: restore as (value: unknown) => void });
}

interface Binding {
  readonly key: string;
  readonly target: HeldTarget;
  /** Whether the command only changes how the window shows the workspace, so need not wait for it to settle. */
  readonly view: boolean;
}

const bindings = new WeakMap<object, Binding>();

/** How many bindings have been made; a binding's count orders it among them. */
let bindCount = 0;

/** The command factories of mounted menus whose items are not drawn while closed. */
const sources = new Set<{ current: (() => unknown) | undefined }>();

/**
 * Registers the factory of commands a component draws only on demand, such as a closed menu's. A gesture held on one of
 * them resolves among what the factory makes while the component is mounted.
 */
export function useCommandSource(factory: (() => unknown) | undefined) {
  const source = useRef(factory);
  useLayoutEffect(() => {
    source.current = factory;
  });
  useLayoutEffect(() => {
    sources.add(source);
    return () => {
      sources.delete(source);
    };
  }, []);
}

const nothingPending: ReadStates = () => 'known';

const gate = {
  /** Whether a workspace is mounted; it settles and runs what is held. */
  active: false,
  settled: true,
  /** Work started with `holdWhile` and not yet done; gestures wait for it as for the workspace. */
  working: 0,
  /** Where each step's reads stand, as the workspace last rendered. */
  states: nothingPending,
  held: [] as Gesture[],
  /** Reads awaited by work already running, each resolved once its steps are known. */
  awaited: [] as { readonly reads: Reads; resolve(): void }[],
  /** The latest binding of each object command's key, with its count. */
  bound: new Map<string, { readonly target: HeldTarget; readonly at: number }>(),
  /** The bindings made before the workspace's latest render; the mounted objects' bindings follow them. */
  rendered: 0,
  /** The bindings made when the workspace last committed. */
  committed: 0,
  /** The window's commands as last rendered. */
  window: [] as readonly { readonly id: string }[],
  rerender: undefined as (() => void) | undefined,
};

/** Records what `command` does, and makes it the latest binding of `key` unless the key is empty. */
export function bindGesture(command: object, key: string, target: HeldTarget, view = false) {
  bindings.set(command, { key, target, view });
  bindCount += 1;
  if (key) gate.bound.set(key, { target, at: bindCount });
}

/** Makes `command` do what `latest`, bound after it, does. */
export function rebindGesture(command: object, latest: object) {
  bindings.set(command, bindings.get(latest)!);
}

const unsettled = () => !gate.settled || gate.working > 0;

/**
 * Invokes a command: at once when nothing is held before it, what it reads is known, and the workspace is settled or
 * the command only changes the view; else held. One whose reads have failed does nothing.
 *
 * A command run marks the workspace unsettled until the workspace renders again, so a gesture made before that
 * render waits for the state the command leaves.
 */
export function invokeGesture(command: { readonly id: string }) {
  const { key, target, view } = bindings.get(command)!;
  const hold = targetHold(target);
  if (hold === 'never') return;
  if (gate.held.length || hold === 'wait' || (unsettled() && !view)) {
    gate.held.push({
      kind: 'command', id: command.id, key, window: gate.window.includes(command), at: bindCount,
      context: contexts.map(({ capture }) => capture()),
    });
    return;
  }
  if (target.enabled) run(target);
}

/**
 * Makes an edit of what the window shows: at once when nothing is held before it and the workspace is settled with
 * every step of `reads` compiled, else held until then, in the order made. It runs against the state of the render it
 * follows, so it reads that state through refs, not its closure.
 */
export function holdEdit(perform: () => void, reads?: Reads) {
  const target = { enabled: true, reads, perform };
  if (gate.held.length || readsHold(gate.states, reads) !== undefined || unsettled()) {
    gate.held.push({ kind: 'edit', target });
    return;
  }
  run(target);
}

/** Changes the selection: at once unless an edit made before it is held, which acts on the selection it was made on. */
export function holdSelection(change: () => void) {
  const target = { enabled: true, perform: change };
  if (gate.held.some(({ kind }) => kind === 'edit')) gate.held.push({ kind: 'selection', target });
  else change();
}

/**
 * `read()` once every step of `reads` is known in the saved revision, for work already running that needs what the
 * saved revision's plan names. It waits for nothing else: a step whose read failed is read as it stands.
 */
export function whenKnown<T>(reads: Reads, read: () => T): Promise<T> {
  return new Promise((resolve) => {
    const done = () => resolve(read());
    if (readsHold(gate.states, reads) !== 'wait') done();
    else gate.awaited.push({ reads, resolve: done });
  });
}

/** How many commands have run; a later count means a later gesture has acted. */
let runCount = 0;

/** The number of commands run so far, so work waiting on the page can tell whether a gesture has acted since it began. */
export function commandsRun() {
  return runCount;
}

function run(target: HeldTarget) {
  if (gate.active) gate.settled = false;
  runCount += 1;
  target.perform();
  gate.rerender?.();
}

/**
 * Runs the first held gesture that may run now, resolved to the command of the state now; false when none can. The
 * first held command or edit goes before the others; a selection change goes once no edit made before it is held.
 */
function runNext() {
  let first = true;
  for (const [index, gesture] of gate.held.entries()) {
    if (gesture.kind === 'selection') {
      if (gate.held.slice(0, index).some(({ kind }) => kind === 'edit')) continue;
      gate.held.splice(index, 1);
      run(gesture.target);
      return true;
    }
    if (!first) continue;
    first = false;
    if (unsettled()) continue;
    const target = gesture.kind === 'command' ? resolve(gesture) : gesture.target;
    const hold = targetHold(target);
    if (hold === 'wait') continue;
    gate.held.splice(index, 1);
    if (!target?.enabled || hold === 'never') return true;
    if (gesture.kind === 'command') contexts.forEach(({ restore }, at) => restore(gesture.context[at]));
    run(target);
    return true;
  }
  return false;
}

/** Resolves the reads awaited whose steps are now known. */
function resolveAwaited() {
  const ready = gate.awaited.filter(({ reads }) => readsHold(gate.states, reads) !== 'wait');
  gate.awaited = gate.awaited.filter((awaited) => !ready.includes(awaited));
  ready.forEach(({ resolve }) => resolve());
}

/**
 * Runs `work`, holding gestures made until it is done as the workspace holds those made while it settles. Outside a
 * workspace, what is held runs once the work is done and its result has rendered.
 */
export async function holdWhile<T>(work: () => Promise<T>): Promise<T> {
  gate.working += 1;
  try {
    return await work();
  } finally {
    gate.working -= 1;
    if (gate.active) gate.rerender?.();
    else setTimeout(drainOutside);
  }
}

/** Outside a workspace, runs one held gesture per task, so each finds the state the one before it rendered. */
function drainOutside() {
  if (gate.active || !runNext()) return;
  setTimeout(drainOutside);
}

/**
 * The command a held gesture runs now. An object's command must have been bound since the workspace last rendered,
 * which every mounted object does by rendering or through its command source; outside a workspace, since the gesture.
 */
function resolve({ id, key, window, at }: Gesture & { kind: 'command' }): HeldTarget | undefined {
  if (!window) {
    const since = gate.active ? Math.max(at, gate.rendered) : at;
    const mounted = () => {
      const found = gate.bound.get(key);
      return found && found.at > since ? found.target : undefined;
    };
    return mounted() ?? (sources.forEach(({ current }) => current?.()), mounted());
  }
  const command = gate.window.find((item) => item.id === id);
  return command && bindings.get(command)?.target;
}

/** Makes `commands` the window's commands, which a gesture held on one of them resolves among. */
export function useWindowCommands(commands: readonly { readonly id: string }[]) {
  useLayoutEffect(() => {
    gate.window = commands;
  });
}

/**
 * Holds the gestures made while the workspace is unsettled or what they read is pending, and runs them one per render
 * once it is not. `states` says where each step's reads stand in the saved revision. A failed save discards what is
 * held.
 */
export function useHeldGestures(settled: boolean, failed: boolean, states: ReadStates = nothingPending) {
  const [, rerender] = useReducer((count: number) => count + 1, 0);
  useLayoutEffect(() => {
    gate.active = true;
    gate.rerender = rerender;
    return () => {
      gate.active = false;
      gate.settled = true;
      gate.states = nothingPending;
      gate.rerender = undefined;
      gate.held = [];
      gate.awaited = [];
      gate.bound.clear();
      gate.window = [];
    };
  }, []);
  useLayoutEffect(() => {
    gate.settled = settled;
    gate.states = states;
    gate.rendered = gate.committed;
    gate.committed = bindCount;
  });
  useEffect(() => {
    if (failed) gate.held = [];
  }, [failed]);
  useEffect(() => {
    resolveAwaited();
    if (gate.held.length && runNext()) rerender();
  });
}

/** Stands for a run the saved revision's own plan has yet to name: that plan is still to be read, or the run's step to compile. */
export const pendingRun = 'pending';

/**
 * The run a view is of, as the saved revision's own plan names it: the run, no run, or `pendingRun`. Work keyed on the
 * run waits while it is pending, and a command that needs it is not enabled.
 */
export type NamedRun = StudioSavedTrainKey | undefined | typeof pendingRun;

/** The run `row` names, if the plan it was read from is the saved revision's (`current`) and its step has compiled there. */
export function namedRunOf(row: { key: StudioSavedTrainKey } | undefined, current: boolean, stepPending: boolean): NamedRun {
  return !current || stepPending ? pendingRun : row?.key;
}

/** `run` when it is known: a reader that treats a pending run as none says so by calling this. */
export function knownRun(run: NamedRun): StudioSavedTrainKey | undefined {
  return run === pendingRun ? undefined : run;
}

/** The saved revision's run of a drawn run's key, once that revision's step is known. */
export type HeldRun = (drawn: StudioSavedTrainKey) => Promise<StudioSavedTrainKey | undefined>;

/**
 * The run an edit made on `drawn` applies to: once the saved revision's step is known, that revision's run with the
 * same key, or none when it has no such run, so nothing is applied to a neighbouring run. `runs` gives the runs the
 * saved revision's plan names for a step, read when the step is known.
 */
export function heldRunOf(runs: (step: string) => readonly StudioSavedTrainKey[]): HeldRun {
  return (drawn) => whenKnown({ compiled: [drawn.step] }, () => runs(drawn.step).find((run) =>
    run.variant === drawn.variant && run.step === drawn.step && run.row === drawn.row));
}

/**
 * The run a control keyed on a run edits: the named run, or while it is pending the drawn one, whose edit waits for
 * the saved revision's run. A pending run leaves the control enabled.
 */
export function editedRun(named: NamedRun, drawn: StudioSavedTrainKey | undefined): StudioSavedTrainKey | undefined {
  return named === pendingRun ? drawn : named;
}
