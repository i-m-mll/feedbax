import {
  StudioEarlierJobsSchema,
  StudioEventWatermarkSchema,
  StudioJobEventSchema,
  StudioMachinesChangedSchema,
  StudioPlanCheckFailedSchema,
  StudioPlanStepCheckedSchema,
  StudioPlanStepCompiledSchema,
  StudioProjectDocumentsChangedSchema,
  StudioProjectReadAgainSchema,
  type StudioCursor,
  type StudioEarlierJobs,
  type StudioJobEvent,
  type StudioPlanCheckFailed,
  type StudioPlanStepChecked,
  type StudioPlanStepCompiled,
  type StudioProjectDocumentsChanged,
  type StudioProjectReadAgain,
} from '@/generated/studioContracts';
import { reconnectDelay } from '@/api/backoff';
import { earlier, frameCursor, streamAfter } from '@/feeds/cursor';
import type { StudioJobConnection, StudioJobMessage, StudioJobPort } from './studioJobConnection';

/**
 * The backend's event stream of every Studio window of one origin. The window holding the lock opens
 * the one EventSource for the union of all windows' subscriptions and publishes what it receives
 * on the channel; the others listen. The stream opens at the cursor of a window's read, never before
 * one, and at the earliest read a window reports since; each window ignores frames at or before its
 * own read. When the holder goes, the lock passes to another window, which reopens the stream after
 * the last cursor it saw. A `read_again` frame makes every window read again, and the stream opens
 * at the first of those reads.
 */
const lockName = 'feedbax-studio-jobs';
const channelName = 'feedbax-studio-jobs';
/** How long a new holder collects the other windows' subscriptions before it opens the stream. */
const gatherMs = 50;

type Topic = { kind: 'jobs'; projectId: string | null; machines: boolean } | { kind: 'folder'; folderId: string };
type Topics = { projects: string[]; folders: string[]; machines: boolean };

type Broadcast =
  | { type: 'topics'; window: string; topics: Topics }
  | { type: 'leave'; window: string }
  | { type: 'hello' }
  | { type: 'retry' }
  | { type: 'state'; state: StudioJobConnection; to?: string }
  | { type: 'read'; cursor: StudioCursor }
  | { type: 'cursor'; cursor: StudioCursor }
  | { type: 'read-again' }
  | { type: 'event'; event: StudioJobEvent; frame: StudioCursor | null }
  | { type: 'earlier-jobs'; read: StudioEarlierJobs; frame: StudioCursor | null }
  | { type: 'machines-changed' }
  | { type: 'plan-step'; compiled: StudioPlanStepCompiled; frame: StudioCursor | null }
  | { type: 'plan-step-checked'; checked: StudioPlanStepChecked; frame: StudioCursor | null }
  | { type: 'plan-check-failed'; failed: StudioPlanCheckFailed; frame: StudioCursor | null }
  | { type: 'documents'; change: StudioProjectDocumentsChanged; frame: StudioCursor | null }
  | { type: 'project-read-again'; change: StudioProjectReadAgain }
  | { type: 'seen'; jobId: string };

class JobStreamHub {
  private readonly id = crypto.randomUUID();
  private readonly channel = new BroadcastChannel(channelName);
  readonly ports = new Map<StudioJobPort, Topic>();
  private connection: StudioJobConnection = 'connecting';
  /** Where the stream opens next: the last frame it sent, or an earlier read; none until a window reads. */
  private cursor: StudioCursor | null = null;
  private shown = true;
  private releaseLock: (() => void) | null = null;

  // Held only while this window holds the lock.
  private holding = false;
  private readonly remote = new Map<string, Topics>();
  private source: EventSource | null = null;
  private opened = '';
  private reopenAttempt = 0;
  private reopenTimer: ReturnType<typeof setTimeout> | undefined;
  private gatherTimer: ReturnType<typeof setTimeout> | undefined;
  private gathering = false;

  constructor() {
    this.channel.onmessage = ({ data }: MessageEvent<Broadcast>) => this.receive(data);
    window.addEventListener('pagehide', () => this.hide());
    window.addEventListener('pageshow', () => this.show());
    this.requestLock();
  }

  open(): StudioJobPort {
    const hub = this;
    const port: StudioJobPort = {
      onmessage: null,
      postMessage(command) {
        switch (command.type) {
          case 'subscribe':
            hub.subscribe(port, { kind: 'jobs', projectId: command.projectId, machines: false });
            break;
          case 'machines': {
            const topic = hub.ports.get(port);
            if (topic?.kind === 'jobs' && topic.machines !== command.shown) {
              hub.ports.set(port, { ...topic, machines: command.shown });
              hub.topicsChanged();
            }
            break;
          }
          case 'subscribe-folder':
            hub.subscribe(port, { kind: 'folder', folderId: command.folderId });
            break;
          case 'release':
            hub.ports.delete(port);
            hub.topicsChanged();
            break;
          case 'retry':
            hub.retry();
            break;
          case 'read':
            hub.publish({ type: 'read', cursor: command.cursor });
            break;
          case 'seen':
            hub.publish({ type: 'seen', jobId: command.jobId });
            break;
        }
      },
      close() {
        port.onmessage = null;
      },
    };
    return port;
  }

  /** Reopens the stream now instead of at the next backoff step. */
  retry() {
    if (this.holding) this.reconcile(true);
    else this.channel.postMessage({ type: 'retry' } satisfies Broadcast);
  }

  private subscribe(port: StudioJobPort, topic: Topic) {
    this.ports.set(port, topic);
    this.topicsChanged();
    if (topic.kind === 'jobs') {
      this.deliver(port, { type: 'attached' });
      this.deliver(port, { type: 'state', state: this.connection });
    }
  }

  private topics(): Topics {
    const projects = new Set<string>();
    const folders = new Set<string>();
    let machines = false;
    for (const topic of this.ports.values()) {
      if (topic.kind === 'folder') folders.add(topic.folderId);
      else {
        if (topic.projectId !== null) projects.add(topic.projectId);
        machines ||= topic.machines;
      }
    }
    return { projects: [...projects], folders: [...folders], machines };
  }

  topicsChanged() {
    if (this.holding) this.reconcile();
    else this.channel.postMessage({ type: 'topics', window: this.id, topics: this.topics() } satisfies Broadcast);
  }

  private deliver(port: StudioJobPort, data: StudioJobMessage) {
    port.onmessage?.({ data });
  }

  private toJobs(data: StudioJobMessage) {
    for (const [port, topic] of this.ports) if (topic.kind === 'jobs') this.deliver(port, data);
  }

  private toFolders(data: StudioJobMessage, folderId?: string) {
    for (const [port, topic] of this.ports) {
      if (topic.kind === 'folder' && (folderId === undefined || topic.folderId === folderId)) this.deliver(port, data);
    }
  }

  /** Sends a message to the other windows and applies it in this one. */
  private publish(message: Broadcast) {
    this.channel.postMessage(message);
    this.apply(message);
  }

  private receive(message: Broadcast) {
    switch (message.type) {
      case 'topics':
        if (!this.holding) return;
        this.remote.set(message.window, message.topics);
        this.channel.postMessage({ type: 'state', state: this.connection, to: message.window } satisfies Broadcast);
        this.reconcile();
        return;
      case 'leave':
        if (this.holding && this.remote.delete(message.window)) this.reconcile();
        return;
      case 'hello':
        if (this.shown) this.channel.postMessage({ type: 'topics', window: this.id, topics: this.topics() } satisfies Broadcast);
        return;
      case 'retry':
        if (this.holding) this.reconcile(true);
        return;
      default:
        if ('to' in message && message.to !== undefined && message.to !== this.id) return;
        this.apply(message);
    }
  }

  private apply(message: Broadcast) {
    switch (message.type) {
      case 'state':
        this.connection = message.state;
        this.toJobs({ type: 'state', state: message.state });
        break;
      case 'read': {
        const next = earlier(this.cursor, message.cursor);
        const moved = next !== this.cursor;
        this.cursor = next;
        // A read before the stream's place may be of a window whose subscription it did not yet carry.
        if (moved && this.holding) this.reconcile(this.source !== null);
        break;
      }
      case 'cursor':
        this.cursor = message.cursor;
        break;
      case 'read-again':
        this.cursor = null;
        this.toJobs({ type: 'read-again' });
        this.toFolders({ type: 'read-again' });
        break;
      case 'event':
        if (message.frame) this.cursor = message.frame;
        this.toJobs({ type: 'event', event: message.event, frame: message.frame });
        break;
      case 'earlier-jobs':
        if (message.frame) this.cursor = message.frame;
        this.toJobs(message);
        break;
      case 'machines-changed':
        this.toJobs({ type: 'machines-changed' });
        break;
      case 'plan-step':
        this.toFolders(message, message.compiled.project_id);
        break;
      case 'plan-step-checked':
        this.toFolders(message, message.checked.project_id);
        break;
      case 'plan-check-failed':
        this.toFolders(message, message.failed.project_id);
        break;
      case 'documents':
        this.toFolders(message, message.change.project_id);
        break;
      case 'project-read-again':
        this.toFolders(message, message.change.project_id);
        break;
      case 'seen':
        this.toJobs({ type: 'seen', jobId: message.jobId });
        break;
    }
  }

  private requestLock() {
    void navigator.locks.request(lockName, () => new Promise<void>((release) => {
      if (!this.shown) {
        release();
        return;
      }
      this.releaseLock = release;
      this.hold();
    }));
  }

  private hold() {
    this.holding = true;
    this.remote.clear();
    this.channel.postMessage({ type: 'hello' } satisfies Broadcast);
    this.setConnection('connecting');
    clearTimeout(this.gatherTimer);
    this.gathering = true;
    this.gatherTimer = setTimeout(() => {
      this.gathering = false;
      this.reconcile(true);
    }, gatherMs);
  }

  /** Stops taking part, handing the stream to another window if this one holds it; as when the page is hidden. */
  hide() {
    this.shown = false;
    if (this.holding) {
      this.holding = false;
      this.gathering = false;
      clearTimeout(this.gatherTimer);
      clearTimeout(this.reopenTimer);
      this.source?.close();
      this.source = null;
      this.opened = '';
      this.releaseLock?.();
      this.releaseLock = null;
    } else {
      this.channel.postMessage({ type: 'leave', window: this.id } satisfies Broadcast);
    }
  }

  /** Takes part again after `hide`. */
  show() {
    if (this.shown) return;
    this.shown = true;
    this.channel.postMessage({ type: 'topics', window: this.id, topics: this.topics() } satisfies Broadcast);
    this.requestLock();
  }

  private setConnection(next: StudioJobConnection) {
    if (this.connection === next) return;
    this.publish({ type: 'state', state: next });
  }

  /** Opens the stream for the union of every window's topics; says whether it opened one. */
  private reconcile(force = false) {
    if (!this.holding || this.gathering && !force) return false;
    this.gathering = false;
    if (this.cursor === null) {
      this.source?.close();
      this.source = null;
      this.opened = '';
      return false;
    }
    const projects = new Set<string>();
    const folders = new Set<string>();
    let machines = false;
    for (const topics of [this.topics(), ...this.remote.values()]) {
      for (const project of topics.projects) projects.add(project);
      for (const folder of topics.folders) folders.add(folder);
      machines ||= topics.machines;
    }
    const selected = JSON.stringify([[...projects].sort(), [...folders].sort(), machines]);
    if (this.source && selected === this.opened && !force) return false;
    this.opened = selected;
    clearTimeout(this.gatherTimer);
    clearTimeout(this.reopenTimer);
    this.reopenTimer = undefined;
    this.source?.close();
    this.source = null;

    const query = new URLSearchParams({ machine: 'true', after: streamAfter(this.cursor) });
    if (machines) query.set('machines', 'true');
    for (const project of projects) query.append('project', project);
    for (const folder of folders) query.append('folder', folder);
    const stream = new EventSource(`/api/events?${query}`);
    this.source = stream;
    const read = (receive: (value: unknown, frame: StudioCursor | null) => void) => (event: Event) => {
      if (this.source !== stream || !(event instanceof MessageEvent)) return;
      const frame = event.lastEventId ? frameCursor(event.lastEventId) : null;
      try {
        if (event.lastEventId && !frame) throw new Error('A frame id is not a cursor');
        receive(JSON.parse(event.data), frame);
      } catch {
        this.lose(stream);
        return;
      }
      if (frame) this.publish({ type: 'cursor', cursor: frame });
    };
    stream.onopen = () => {
      if (this.source !== stream) return;
      this.reopenAttempt = 0;
      this.publish({ type: 'state', state: 'connected' });
    };
    stream.onerror = () => {
      if (this.source !== stream) return;
      // The browser retries a stream that lost its connection; one it closed is reopened here.
      if (stream.readyState === EventSource.CLOSED) this.lose(stream);
      else this.publish({ type: 'state', state: 'disconnected' });
    };
    stream.onmessage = read((data, frame) => {
      this.publish({ type: 'event', event: StudioJobEventSchema.parse(data), frame });
    });
    stream.addEventListener('earlier_jobs', read((data, frame) => {
      this.publish({ type: 'earlier-jobs', read: StudioEarlierJobsSchema.parse(data), frame });
    }));
    stream.addEventListener('venue_event', read((data) => {
      const event = StudioJobEventSchema.parse(data);
      if (event.venue) this.publish({ type: 'event', event, frame: null });
    }));
    stream.addEventListener('heartbeat', read((data) => {
      StudioEventWatermarkSchema.parse(data);
      this.setConnection('connected');
    }));
    stream.addEventListener('documents', read((data, frame) => {
      this.publish({ type: 'documents', change: StudioProjectDocumentsChangedSchema.parse(data), frame });
    }));
    stream.addEventListener('project_read_again', read((data) => {
      this.publish({ type: 'project-read-again', change: StudioProjectReadAgainSchema.parse(data) });
    }));
    stream.addEventListener('plan_step', read((data, frame) => {
      this.publish({ type: 'plan-step', compiled: StudioPlanStepCompiledSchema.parse(data), frame });
    }));
    stream.addEventListener('plan_step_checked', read((data, frame) => {
      this.publish({ type: 'plan-step-checked', checked: StudioPlanStepCheckedSchema.parse(data), frame });
    }));
    stream.addEventListener('plan_check_failed', read((data, frame) => {
      this.publish({ type: 'plan-check-failed', failed: StudioPlanCheckFailedSchema.parse(data), frame });
    }));
    stream.addEventListener('machines_changed', read((data) => {
      StudioMachinesChangedSchema.parse(data);
      this.publish({ type: 'machines-changed' });
    }));
    stream.addEventListener('read_again', read((data) => {
      StudioEventWatermarkSchema.parse(data);
      stream.close();
      this.source = null;
      this.opened = '';
      this.publish({ type: 'read-again' });
      this.setConnection('connecting');
    }));
    return true;
  }

  /** Closes a failed stream and opens it again after the next backoff step. */
  private lose(stream: EventSource) {
    stream.close();
    this.source = null;
    this.publish({ type: 'state', state: 'disconnected' });
    clearTimeout(this.reopenTimer);
    this.reopenTimer = setTimeout(() => this.reconcile(true), reconnectDelay(this.reopenAttempt++));
  }
}

let hub: JobStreamHub | undefined;

/**
 * Hands the stream on before a native window closes: a closed window's page is not unloaded, so it would otherwise keep
 * the lock.
 */
export const leaveJobStream = () => hub?.hide();
export const retryJobStream = () => hub?.retry();

/** Opens a subscriber's port to the window's job stream. */
export function openJobPort(): StudioJobPort {
  hub ??= new JobStreamHub();
  return hub.open();
}
