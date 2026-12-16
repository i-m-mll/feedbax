import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type PropsWithChildren,
} from 'react';
import { skipToken, useQueries, useQuery, useQueryClient, type UseQueryResult } from '@tanstack/react-query';
import {
  acknowledgeStudioJob,
  fetchStudioJobFrame,
  fetchStudioJobLog,
  fetchStudioJobs,
  fetchStudioRunEvents,
  fetchTrainMetricHistory,
  resumeStudioJob,
  stopStudioJobs,
  warmStudioWorkers,
} from '@/api/jobs';
import type {
  StudioActivityJob, StudioCursor, StudioEarlierJobs, StudioJobEvent, StudioJobLog, StudioJobSnapshot, StudioRunFrame, StudioTrainMetricHistory,
} from '@/generated/studioContracts';
import { studioFormat, studioName, studioRunStatus, studioStep } from '@/components/activity/studioVocabulary';
import { isAfter } from '@/feeds/cursor';
import type { StudioJobCommand, StudioJobMessage, StudioJobPort } from '@/jobs/studioJobConnection';
import { openJobPort } from '@/jobs/studioJobStream';
import { serviceDidNotRespond, serviceResponded, streamChanged } from '@/api/connection';

const jobsKey = ['studio-jobs'] as const;
const runKey = (jobId: string) => ['studio-run-events', jobId] as const;
const framesKey = ['studio-job-frame'] as const;
const frameKey = (jobId: string) => [...framesKey, jobId] as const;
const eventSource = (venue: StudioJobEvent['venue']) => venue
  ? JSON.stringify([venue.session_id, venue.stream_id]) : 'local';
/** An event's identity within its run: its source and its place in that source's Host stream. */
const eventId = (event: StudioJobEvent) => `${eventSource(event.venue)} ${event.cursor}`;

/** `held` with the events of `more` it does not already hold, in the order they came. */
function withEvents(held: StudioJobEvent[], more: readonly StudioJobEvent[]): StudioJobEvent[] {
  const ids = new Set(held.map(eventId));
  const added = more.filter((event) => !ids.has(eventId(event)));
  return added.length ? [...held, ...added] : held;
}

/** The stream's events for each run whose read is in flight, merged into the read when it returns. */
const arriving = new Map<string, StudioJobEvent[]>();

const StudioJobsContext = createContext<{
  projectId: string | null;
  refresh: () => void;
  acknowledge: (jobId: string) => Promise<void>;
  /** Marks the machines shown until the returned function is called; the window reads and follows them meanwhile. */
  showMachines: () => () => void;
} | null>(null);

function useStudioJobsContext() {
  const context = useContext(StudioJobsContext);
  if (!context) throw new Error('Studio jobs require a connection provider');
  return context;
}

export function StudioJobsProvider({ children, projectId }: PropsWithChildren<{ projectId: string | null }>) {
  const cache = useQueryClient();
  const parent = useContext(StudioJobsContext);
  const parentRefresh = parent?.refresh;
  const parentShowMachines = parent?.showMachines;
  const ownsSnapshot = parentRefresh === undefined;
  /** How many shown parts of the window read the machines. */
  const machinesShown = useRef(0);
  const machinesChanged = useRef<(() => void) | null>(null);
  const [announcements, setAnnouncements] = useState<{ id: number; text: string }[]>([]);
  const announcementId = useRef(0);
  const retry = useRef<(() => void) | null>(null);
  const activePort = useRef<StudioJobPort | null>(null);

  useEffect(() => {
    let port: StudioJobPort | null = null;
    let generation = 0;
    let readBoundary: AbortController | undefined;
    /** What arrived while a read is in flight, applied in order once it returns. */
    let buffered: (() => void)[] | null = null;
    /** The last frame this window applied, or its read's cursor: frames at or before it are already held. */
    let through: StudioCursor | null = null;
    let snapshotReady = false;
    let machineUpdatePending = false;
    let streamLost = false;
    const statuses = new Map<string, StudioActivityJob['status']>();
    let initialSnapshot = true;

    function announce(jobs: readonly StudioActivityJob[], silent = false) {
      if (!ownsSnapshot) return;
      const updates = jobs.flatMap((job) => {
        if (projectId !== null && projectId !== job.project_id) return [];
        const previous = statuses.get(job.job_id);
        statuses.set(job.job_id, job.status);
        // A job first met ended and seen is an earlier one, not news.
        if (silent || previous === job.status || previous === undefined && job.seen) return [];
        const run = [
          projectId === null && job.project_id,
          studioStep(job.kind).name,
          job.label,
          job.scenario_id !== 'default' && job.scenario_id,
        ].filter(Boolean).join(' · ');
        return [{ id: ++announcementId.current,
          text: studioFormat('runAnnouncement', { run, status: studioRunStatus(job.status) }) }];
      });
      if (updates.length) setAnnouncements((items) => [...items, ...updates].slice(-20));
    }

    /** Moves `through` to `frame`; whether the window does not already hold what the frame carries. */
    function advances(frame: StudioCursor | null) {
      if (!frame) return true;
      if (!through || !isAfter(frame, through)) return false;
      through = frame;
      return true;
    }

    function applyEarlier({ jobs: read, unreadable, earlier }: StudioEarlierJobs, frame: StudioCursor | null) {
      if (!advances(frame) || !ownsSnapshot) return;
      cache.setQueryData<StudioJobSnapshot>(jobsKey, (snapshot) => {
        if (!snapshot) return snapshot;
        // A job already held is a machine's, whose row says more than this Mac's.
        const held = new Set(snapshot.jobs.map(({ job_id }) => job_id));
        // Another window's read may have tried again a job this window holds as unreadable.
        const arrived = new Set([...read, ...unreadable].map(({ job_id }) => job_id));
        return {
          ...snapshot, earlier, jobs: [...read.filter(({ job_id }) => !held.has(job_id)), ...snapshot.jobs],
          unreadable: [...unreadable, ...snapshot.unreadable.filter(({ job_id }) => !arrived.has(job_id))],
        };
      });
      announce(read.filter(({ job_id }) => !statuses.has(job_id)));
    }

    function apply(event: StudioJobEvent, frame: StudioCursor | null) {
      if (!advances(frame)) return;
      const { activity, unreadable } = event;
      if (event.kind === 'frame') void cache.invalidateQueries({ queryKey: frameKey(event.job_id), exact: true });
      if ((activity || unreadable) && ownsSnapshot && !event.venue) {
        cache.setQueryData<StudioJobSnapshot>(jobsKey, (snapshot) => {
          if (!snapshot) return snapshot;
          const others = snapshot.jobs.filter((job) => job.job_id !== event.job_id);
          // Jobs are listed in the order of their latest change, as the held snapshot lists them.
          const jobs = activity ? [...others, activity] : others;
          const unread = snapshot.unreadable.filter((record) => record.job_id !== event.job_id);
          return { ...snapshot, jobs, unreadable: unreadable ? [...unread, unreadable] : unread };
        });
        if (activity && snapshotReady) announce([activity]);
      }
      const pending = arriving.get(event.job_id);
      if (pending) pending.push(event);
      else cache.setQueryData<StudioJobEvent[]>(runKey(event.job_id), (events) => events && withEvents(events, [event]));
    }

    function arrive(applied: () => void) {
      if (buffered) buffered.push(applied);
      else applied();
    }

    async function hydrate() {
      const current = ++generation;
      readBoundary?.abort();
      const boundary = new AbortController();
      readBoundary = boundary;
      buffered = [];
      snapshotReady = false;
      if (ownsSnapshot) await cache.cancelQueries({ queryKey: jobsKey, exact: true });
      if (current !== generation) return;
      try {
        const snapshot = ownsSnapshot ? await cache.fetchQuery({
          queryKey: jobsKey,
          queryFn: () => fetchStudioJobs(boundary.signal, machinesShown.current > 0),
          staleTime: 0,
        }) : await fetchStudioJobs(boundary.signal, machinesShown.current > 0);
        if (current !== generation) return;
        through = snapshot.cursor;
        port?.postMessage({ type: 'read', cursor: snapshot.cursor } satisfies StudioJobCommand);
        // A frame notice may have been missed while the stream was away.
        void cache.invalidateQueries({ queryKey: framesKey });
        announce(snapshot.jobs, initialSnapshot);
        initialSnapshot = false;
        snapshotReady = true;
      } catch {
        // The failed query carries the error and remains available for retry.
        if (current === generation && ownsSnapshot) snapshotReady = !initialSnapshot;
      } finally {
        if (current === generation) {
          const arrived = buffered ?? [];
          buffered = null;
          for (const applied of arrived) applied();
          if (machineUpdatePending) {
            machineUpdatePending = false;
            void hydrate();
          }
        }
      }
    }

    function warm() {
      if (ownsSnapshot && projectId !== null) void warmStudioWorkers().catch(() => undefined);
    }

    function open() {
      if (port) return;
      warm();
      port = openJobPort();
      activePort.current = port;
      port.onmessage = ({ data }: { data: StudioJobMessage }) => {
        switch (data.type) {
          case 'attached':
            void hydrate();
            break;
          case 'read-again':
            through = null;
            // What the shown runs hold may predate what the backend can say changed; they are read again.
            void cache.invalidateQueries({ queryKey: ['studio-run-events'] });
            void hydrate();
            break;
          case 'state':
            streamChanged(data.state === 'connected');
            if (data.state === 'connecting') snapshotReady = false;
            if (data.state === 'disconnected') {
              streamLost = true;
              snapshotReady = false;
              serviceDidNotRespond();
            }
            if (data.state === 'connected') {
              serviceResponded();
              if (streamLost) warm();
              streamLost = false;
              // A shown run on a machine may have moved between its read and this stream, which carries its events.
              if (machinesShown.current > 0) void cache.invalidateQueries({ queryKey: ['studio-run-events'] });
            }
            if (data.state === 'connected' && !snapshotReady && buffered === null) void hydrate();
            break;
          case 'event':
            arrive(() => apply(data.event, data.frame));
            break;
          case 'earlier-jobs':
            arrive(() => applyEarlier(data.read, data.frame));
            break;
          case 'machines-changed':
            if (ownsSnapshot) {
              if (buffered) machineUpdatePending = true;
              else void hydrate();
            }
            break;
          case 'seen':
            setSeen(data.jobId);
            break;
        }
      };
      port.postMessage({ type: 'subscribe', projectId } satisfies StudioJobCommand);
    }

    function close() {
      generation += 1;
      readBoundary?.abort();
      if (ownsSnapshot) void cache.cancelQueries({ queryKey: jobsKey, exact: true });
      if (port) {
        port.onmessage = null;
        port.postMessage({ type: 'release' } satisfies StudioJobCommand);
        port.close();
      }
      activePort.current = null;
      port = null;
    }

    function setSeen(jobId: string) {
      cache.setQueryData<StudioJobSnapshot>(jobsKey, (snapshot) => snapshot && ({
        ...snapshot,
        jobs: snapshot.jobs.map((job) => job.job_id === jobId ? { ...job, seen: true } : job),
      }));
    }

    function retryConnection() {
      parentRefresh?.();
      warm();
      if (!port) open();
      else {
        if (ownsSnapshot) port.postMessage({ type: 'retry' } satisfies StudioJobCommand);
        void hydrate();
      }
    }
    retry.current = retryConnection;
    machinesChanged.current = () => {
      port?.postMessage({ type: 'machines', shown: machinesShown.current > 0 } satisfies StudioJobCommand);
      void hydrate();
    };
    open();
    window.addEventListener('pagehide', close);
    window.addEventListener('pageshow', open);
    if (ownsSnapshot) window.addEventListener('studio-native-reconnected', retryConnection);
    return () => {
      window.removeEventListener('pagehide', close);
      window.removeEventListener('pageshow', open);
      window.removeEventListener('studio-native-reconnected', retryConnection);
      retry.current = null;
      machinesChanged.current = null;
      close();
    };
  }, [cache, ownsSnapshot, parentRefresh, projectId]);

  const refresh = useCallback(() => retry.current?.(), []);
  const showMachines = useCallback(() => {
    if (parentShowMachines) return parentShowMachines();
    if (machinesShown.current++ === 0) machinesChanged.current?.();
    let shown = true;
    return () => {
      if (!shown) return;
      shown = false;
      if (--machinesShown.current === 0) machinesChanged.current?.();
    };
  }, [parentShowMachines]);
  const context = useMemo(() => ({
    projectId,
    refresh,
    showMachines,
    acknowledge: async (jobId: string) => {
      const result = await acknowledgeStudioJob(jobId);
      activePort.current?.postMessage({ type: 'seen', jobId: result.job_id } satisfies StudioJobCommand);
    },
  }), [projectId, refresh, showMachines]);

  return <StudioJobsContext.Provider value={context}>
    {children}
    {ownsSnapshot && <div role="log" aria-label={studioName('status')} aria-live="polite" aria-relevant="additions" className="sr-only">
      {announcements.map(({ id, text }) => <div key={id}>{text}</div>)}
    </div>}
  </StudioJobsContext.Provider>;
}

/** Reads and follows the machines while `shown`, as a part of the window that shows them. */
export function useMachinesShown(shown = true) {
  const { showMachines } = useStudioJobsContext();
  useEffect(() => shown ? showMachines() : undefined, [shown, showMachines]);
}

export function useStudioJobs() {
  return useQuery<StudioJobSnapshot>({ queryKey: jobsKey, queryFn: skipToken });
}

/** The project whose window this is, or null in the standalone Activity window. */
export function useStudioJobsProject() {
  return useStudioJobsContext().projectId;
}

export function useStudioUnreadableJobs() {
  const { projectId } = useStudioJobsContext();
  const snapshot = useStudioJobs();
  return useMemo(() => (snapshot.data?.unreadable ?? [])
    .filter((record) => projectId === null || record.project_id === projectId), [projectId, snapshot.data]);
}

function runEvents(results: UseQueryResult<StudioJobEvent[]>[]) {
  return {
    events: results.flatMap(({ data }) => data ?? []),
    isPending: results.some(({ isPending }) => isPending),
    error: results.find(({ isError }) => isError)?.error ?? null,
    retry: () => { for (const result of results) if (result.isError) void result.refetch(); },
  };
}

/** The events of the runs `jobIds`, each read when it is first shown and then followed on the stream. */
export function useStudioRunEvents(jobIds: readonly string[]) {
  return useQueries({
    queries: jobIds.map((jobId) => ({
      queryKey: runKey(jobId),
      queryFn: async ({ signal }: { signal: AbortSignal }) => {
        const during = [...arriving.get(jobId) ?? []];
        arriving.set(jobId, during);
        try {
          const { events } = await fetchStudioRunEvents(jobId, signal);
          return withEvents(events, during);
        } finally {
          // A later read of the run has its own.
          if (arriving.get(jobId) === during) arriving.delete(jobId);
        }
      },
      staleTime: Infinity,
    })),
    combine: runEvents,
  });
}

/** The latest frame of a Train attempt's lineage, read again on the attempt's `frame` notice. */
export function useStudioJobFrame(jobId: string) {
  return useQuery<StudioRunFrame>({
    queryKey: frameKey(jobId),
    queryFn: ({ signal }) => fetchStudioJobFrame(jobId, signal),
    staleTime: Infinity,
  });
}

/** How long one read of a live job's log waits for the job to print. */
const LOG_FOLLOW_SECONDS = 20;
/** The bytes one read of earlier lines of a log asks for. */
const LOG_PAGE = 65536;

/**
 * A job's log as far as it has been read: its last lines when first shown, then what the job prints while `live`, and
 * earlier lines on `earlier()`. A job shown in its place is a new use of the hook, so give its user a `key`.
 */
export function useStudioJobLog(jobId: string, live: boolean) {
  const [log, setLog] = useState<StudioJobLog | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [attempt, setAttempt] = useState(0);
  const read = useRef<StudioJobLog | null>(null);
  const reading = useRef(false);
  const exhausted = useRef(false);
  const shown = useCallback((next: StudioJobLog) => {
    read.current = next;
    setLog(next);
  }, []);
  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    const part = async (range: Parameters<typeof fetchStudioJobLog>[1]) => {
      const result = await fetchStudioJobLog(jobId, range, signal);
      signal.throwIfAborted();
      return result;
    };
    void (async () => {
      if (read.current === null) {
        shown(await part({}));
        if (!live) return;
      }
      do {
        const { end } = read.current!;
        const after = await part({ start: end, wait: live ? LOG_FOLLOW_SECONDS : 0 });
        const current = read.current!;
        if (after.start === current.end && after.end > current.end) {
          shown({ ...current, text: current.text + after.text, end: after.end });
        } else if (after.start > current.end) {
          // The log was cut between reads: what follows the held end is no longer there to join.
          shown(after);
        }
      } while (live);
    })().catch((thrown: unknown) => { if (!signal.aborted) setError(thrown); });
    return () => controller.abort();
  }, [jobId, live, attempt, shown]);
  const leaving = useRef<AbortController>(null);
  useEffect(() => {
    const controller = leaving.current = new AbortController();
    return () => controller.abort();
  }, []);
  const earlier = useCallback(async () => {
    const first = read.current;
    if (first === null || first.start === 0 || reading.current || exhausted.current) return;
    reading.current = true;
    const start = Math.max(0, first.start - LOG_PAGE);
    const { signal } = leaving.current!;
    try {
      const before = await fetchStudioJobLog(jobId, { start, limit: first.start - start }, signal);
      // Nothing earlier is held where the log is read from.
      if (before.text === '') exhausted.current = true;
      const current = read.current!;
      if (before.end === current.start) shown({ ...current, text: before.text + current.text, start: before.start });
    } catch (thrown) {
      if (!signal.aborted) setError(thrown);
    } finally {
      reading.current = false;
    }
  }, [jobId, shown]);
  const retry = useCallback(() => {
    setError(null);
    setAttempt((count) => count + 1);
  }, []);
  return { log, error, earlier, retry };
}

/** The intervals a completed Train's retained metric history is read in: the resolution its chart draws. */
const TRAIN_METRIC_INTERVALS = 256;

/**
 * The retained metric histories of completed Train attempts, by attempt. An attempt whose history could not be read
 * maps to `null`, and `error` says why.
 */
export function useTrainMetricHistories(projectId: string, jobIds: readonly string[]) {
  const attempts = JSON.stringify(jobIds);
  const combine = useCallback((results: UseQueryResult<StudioTrainMetricHistory>[]) => {
    const ids = JSON.parse(attempts) as string[];
    return {
      retained: new Map(results.flatMap(({ data, isError }, index): [string, StudioTrainMetricHistory | null][] =>
        data ? [[ids[index], data]] : isError ? [[ids[index], null]] : [])),
      error: results.find(({ isError }) => isError)?.error,
      retry: () => { for (const result of results) if (result.isError) void result.refetch(); },
    };
  }, [attempts]);
  return useQueries({
    queries: jobIds.map((jobId) => ({
      queryKey: ['train-metric-history', projectId, jobId, TRAIN_METRIC_INTERVALS] as const,
      queryFn: ({ signal }: { signal: AbortSignal }) => fetchTrainMetricHistory(projectId, jobId, TRAIN_METRIC_INTERVALS, signal),
      staleTime: Infinity,
    })),
    combine,
  });
}

export function useStudioJobActions() {
  const { refresh, acknowledge } = useStudioJobsContext();
  const resumeTokens = useRef(new Map<string, string>());
  return useMemo(() => ({
    refresh,
    stop: stopStudioJobs,
    seen: acknowledge,
    /** Resume attempt `job` as the saved row it ran, to update `until` when given. */
    async resume(job: Pick<StudioActivityJob, 'project_id' | 'job_id' | 'run_key'>, until?: number) {
      const key = JSON.stringify([job.project_id, job.job_id, until]);
      const token = resumeTokens.current.get(key) ?? crypto.randomUUID();
      resumeTokens.current.set(key, token);
      const [variant, step, row] = JSON.parse(job.run_key) as [string, string, string];
      const result = await resumeStudioJob(job.project_id, job.job_id, { variant, step, row }, token, until);
      resumeTokens.current.delete(key);
      return result;
    },
  }), [refresh, acknowledge]);
}
