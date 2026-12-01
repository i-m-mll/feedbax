import { useSyncExternalStore } from 'react';
import { reconnectDelay } from './backoff';

/**
 * The window's connection to the Studio service. It is connected only while its requests are
 * answered and its event stream is open; it is unreachable while a request goes unanswered and
 * the service's health does not answer either. Connecting is never shown; it holds gestures until
 * the window settles.
 */
export type StudioConnection =
  | { kind: 'connected' }
  | { kind: 'connecting' }
  | { kind: 'unreachable' };

/** How long the window goes unconnected after a request fails before it says the service is unreachable. */
const unreachableGraceMs = 1000;
const probeTimeoutMs = 5000;

let state: StudioConnection = { kind: 'connecting' };
/** When a request first went unanswered since the window was last connected. */
let failedSince: number | undefined;
let probing = false;
let probeFailed = false;
let streamOpen = false;
let attempt = 0;
let timer: ReturnType<typeof setTimeout> | undefined;
let unreachableShown = false;
let unreachableTimer: ReturnType<typeof setTimeout> | undefined;
const listeners = new Set<() => void>();

function notify() {
  for (const listener of listeners) listener();
}

/**
 * A window that has not been connected for the grace period since a request failed shows the
 * service as unreachable, whatever the failure; it stays shown until the window is connected again.
 * A window still loading, with no request failed, shows nothing; past the grace it asks the
 * service's health, whose failure counts as a failed request.
 */
function showUnreachable() {
  if (state.kind === 'connected') {
    clearTimeout(unreachableTimer);
    unreachableTimer = undefined;
    unreachableShown = false;
    failedSince = undefined;
  } else if (failedSince !== undefined && !unreachableShown && unreachableTimer === undefined) {
    unreachableTimer = setTimeout(() => {
      unreachableTimer = undefined;
      unreachableShown = true;
      notify();
    }, Math.max(0, failedSince + unreachableGraceMs - Date.now()));
  }
}

function publish(next: StudioConnection) {
  state = next;
  showUnreachable();
  notify();
}

function settle() {
  const kind = probing ? probeFailed ? 'unreachable' : 'connecting' : streamOpen ? 'connected' : 'connecting';
  if (kind === state.kind) return;
  publish({ kind });
}

function schedule(delay: number) {
  clearTimeout(timer);
  timer = setTimeout(() => void probe(), delay);
}

async function probe() {
  timer = undefined;
  try {
    const response = await fetch('/api/health', { signal: AbortSignal.timeout(probeTimeoutMs) });
    void response.body?.cancel();
    serviceResponded();
  } catch {
    if (!probing) return;
    failedSince ??= Date.now();
    probeFailed = true;
    settle();
    showUnreachable();
    schedule(reconnectDelay(++attempt));
  }
}

export function serviceResponded() {
  probing = false;
  probeFailed = false;
  attempt = 0;
  clearTimeout(timer);
  timer = undefined;
  settle();
}

function askHealth(delay: number) {
  if (probing) return;
  probing = true;
  attempt = 0;
  settle();
  schedule(delay);
}

export function serviceDidNotRespond() {
  if (probing) return;
  failedSince ??= Date.now();
  askHealth(reconnectDelay(0));
  showUnreachable();
}

setTimeout(() => {
  if (state.kind !== 'connected') askHealth(0);
}, unreachableGraceMs);

/** Records whether the window's event stream is open; the stream reopens itself. */
export function streamChanged(open: boolean) {
  streamOpen = open;
  settle();
}

/** Tries the service now instead of at the next backoff step. */
export function retryConnection() {
  if (!probing) return;
  schedule(0);
}

export function getConnection() {
  return state;
}

export function subscribeConnection(listener: () => void) {
  listeners.add(listener);
  return () => { listeners.delete(listener); };
}

export function useConnection() {
  return useSyncExternalStore(subscribeConnection, getConnection);
}

/** Whether the window shows that the service cannot be reached. */
export function getUnreachableShown() {
  return unreachableShown;
}

export function useUnreachableShown() {
  return useSyncExternalStore(subscribeConnection, getUnreachableShown);
}
