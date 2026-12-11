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
  fetchStudioJobHistory,
  fetchStudioJobLog,
  fetchStudioJobs,
  fetchTrainMetricHistory,
  resumeStudioJob,
  stopStudioJobs,
  warmStudioWorkers,
} from '@/api/jobs';
import type {
  StudioActivityJob, StudioJobEvent, StudioJobLog, StudioJobSnapshot, StudioRunFrame, StudioTrainMetricHistory,
} from '@/generated/studioContracts';
import { studioFormat, studioName, studioRunStatus, studioStep } from '@/components/activity/studioVocabulary';
import type { StudioJobCommand, StudioJobMessage, StudioJobPort } from '@/jobs/studioJobConnection';
import { openJobPort } from '@/jobs/studioJobStream';
import { serviceDidNotRespond, serviceResponded, streamChanged } from '@/api/connection';

const jobsKey = ['studio-jobs'] as const;
const historyKey = (projectId: string | null) => ['studio-job-history', projectId] as const;
const framesKey = ['studio-job-frame'] as const;
const frameKey = (jobId: string) => [...framesKey, jobId] as const;
const eventSource = (venue: StudioJobEvent['venue']) => venue
  ? JSON.stringify([venue.session_id, venue.stream_id]) : 'local';

const StudioJobsContext = createContext<{
  projectId: string | null;
  refresh: () => void;
  acknowledge: (jobId: string) => Promise<void>;
} | null>(null);

function useStudioJobsContext() {
  const context = useContext(StudioJobsContext);
  if (!context) throw new Error('Studio jobs require a connection provider');
  return context;
}

export function StudioJobsProvider({ children, projectId }: PropsWithChildren<{ projectId: string | null }>) {
  const cache = useQueryClient();
  const parentRefresh = useContext(StudioJobsContext)?.refresh;
  const ownsSnapshot = parentRefresh === undefined;
  // The window owns replay. Closing its last inspector must not cancel it.
  useQuery<StudioJobEvent[]>({
    queryKey: historyKey(projectId),
    queryFn: skipToken,
    notifyOnChangeProps: [],
  });
  const [announcements, setAnnouncements] = useState<{ id: number; text: string }[]>([]);
  const announcementId = useRef(0);
  const retry = useRef<(() => void) | null>(null);
  const activePort = useRef<StudioJobPort | null>(null);

  useEffect(() => {
    let port: StudioJobPort | null = null;
    let generation = 0;
    let historyBoundary: AbortController | undefined;
    let buffered: StudioJobEvent[] | null = null;
    let historyReady = false;
    let snapshotReady = false;
    let machineUpdatePending = false;
    let streamLost = false;
    let historyCursors = new Map<string, number>();
    let announcedThrough = 0;
    const statuses = new Map<string, StudioActivityJob['status']>();
    let initialSnapshot = true;
    const history = historyKey(projectId);

    function announce(jobs: readonly StudioActivityJob[], silent = false) {
      if (!ownsSnapshot) return;
      const updates = jobs.flatMap((job) => {
        if (projectId !== null && projectId !== job.project_id) return [];
        const previous = statuses.get(job.job_id);
        statuses.set(job.job_id, job.status);
        if (silent || previous === job.status) return [];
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

    function apply(event: StudioJobEvent) {
      const { activity, unreadable } = event;
      if (event.kind === 'frame' && !event.venue) void cache.invalidateQueries({ queryKey: frameKey(event.job_id), exact: true });
      if ((activity || unreadable) && ownsSnapshot && !event.venue) {
        cache.setQueryData<StudioJobSnapshot>(jobsKey, (snapshot) => {
          if (!snapshot || event.cursor <= snapshot.cursor) return snapshot;
          const others = snapshot.jobs.filter((job) => job.job_id !== event.job_id);
          // Jobs are listed in the order of their latest change, as the held snapshot lists them.
          const jobs = activity ? [...others, activity] : others;
          const unread = snapshot.unreadable.filter((record) => record.job_id !== event.job_id);
          return { ...snapshot, cursor: event.cursor, jobs, unreadable: unreadable ? [...unread, unreadable] : unread };
        });
        if (activity && snapshotReady && event.cursor > announcedThrough) {
          announcedThrough = event.cursor;
          announce([activity]);
        }
      }
      if (projectId === event.project_id && historyReady) {
        const source = eventSource(event.venue);
        if ((historyCursors.get(source) ?? 0) >= event.cursor) return;
        historyCursors.set(source, event.cursor);
        cache.setQueryData<StudioJobEvent[]>(history, (events = []) => [...events, event]);
      }
    }

    async function hydrate(rebuildHistory = false) {
      const current = ++generation;
      historyBoundary?.abort();
      const boundary = new AbortController();
      historyBoundary = boundary;
      buffered = [];
      historyReady = false;
      snapshotReady = false;
      await Promise.all([
        ownsSnapshot && cache.cancelQueries({ queryKey: jobsKey, exact: true }),
        cache.cancelQueries({ queryKey: history, exact: true }),
      ]);
      if (current !== generation) return;
      let through = 0;
      try {
        const snapshot = ownsSnapshot ? await cache.fetchQuery({
          queryKey: jobsKey,
          queryFn: () => fetchStudioJobs(boundary.signal),
          staleTime: 0,
        }) : await fetchStudioJobs(boundary.signal);
        if (current !== generation) return;
        through = snapshot.cursor;
        // A frame notice may have been missed while the stream was away.
        void cache.invalidateQueries({ queryKey: framesKey });
        announcedThrough = through;
        announce(snapshot.jobs, initialSnapshot);
        initialSnapshot = false;
        snapshotReady = true;
        if (projectId !== null) {
          const venues = snapshot.venue_cursors ?? [];
          const retained = rebuildHistory ? undefined : cache.getQueryData<StudioJobEvent[]>(history);
          const before = (source: string, oldest: number, through: number) => {
            const cursor = retained && historyCursors.get(source);
            return cursor !== undefined && cursor >= oldest && cursor <= through ? cursor : oldest;
          };
          const localStart = before('local', snapshot.oldest_cursor, snapshot.cursor);
          const venueStarts = new Map(venues.map((venue) => [eventSource(venue), before(eventSource(venue), 0, venue.cursor)]));
          const retainedEvents = (retained ?? []).filter((event) => event.venue
            ? event.cursor <= (venueStarts.get(eventSource(event.venue)) ?? 0)
            : event.cursor > snapshot.oldest_cursor && event.cursor <= localStart);
          await cache.fetchQuery({
            queryKey: history,
            queryFn: async () => [
              ...retainedEvents,
              ...(await Promise.all([
                fetchStudioJobHistory(projectId, localStart, snapshot.cursor, boundary.signal),
                ...venues.map((venue) =>
                  fetchStudioJobHistory(projectId, venueStarts.get(eventSource(venue)) ?? 0, venue.cursor, boundary.signal, venue)),
              ])).flat(),
            ],
            staleTime: 0,
          });
          if (current !== generation) return;
          historyCursors = new Map([
            ['local', snapshot.cursor],
            ...venues.map((venue) => [eventSource(venue), venue.cursor] as const),
          ]);
        }
        if (current !== generation) return;
        historyReady = true;
      } catch {
        // The failed query carries the error and remains available for retry.
        if (current === generation && ownsSnapshot) snapshotReady = !initialSnapshot;
      } finally {
        if (current === generation) {
          const arrived = buffered ?? [];
          buffered = null;
          for (const event of arrived) {
            if (event.venue || event.cursor > through) apply(event);
          }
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
          case 'reset':
            void hydrate(true);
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
            }
            if (data.state === 'connected' && !snapshotReady && buffered === null) void hydrate();
            break;
          case 'event':
            if (buffered) buffered.push(data.event);
            else apply(data.event);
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
      historyBoundary?.abort();
      if (ownsSnapshot) void cache.cancelQueries({ queryKey: jobsKey, exact: true });
      void cache.cancelQueries({ queryKey: history, exact: true });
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
    open();
    window.addEventListener('pagehide', close);
    window.addEventListener('pageshow', open);
    if (ownsSnapshot) window.addEventListener('studio-native-reconnected', retryConnection);
    return () => {
      window.removeEventListener('pagehide', close);
      window.removeEventListener('pageshow', open);
      window.removeEventListener('studio-native-reconnected', retryConnection);
      retry.current = null;
      close();
    };
  }, [cache, ownsSnapshot, parentRefresh, projectId]);

  const refresh = useCallback(() => retry.current?.(), []);
  const context = useMemo(() => ({
    projectId,
    refresh,
    acknowledge: async (jobId: string) => {
      const result = await acknowledgeStudioJob(jobId);
      activePort.current?.postMessage({ type: 'seen', jobId: result.job_id } satisfies StudioJobCommand);
    },
  }), [projectId, refresh]);

  return <StudioJobsContext.Provider value={context}>
    {children}
    {ownsSnapshot && <div role="log" aria-label={studioName('status')} aria-live="polite" aria-relevant="additions" className="sr-only">
      {announcements.map(({ id, text }) => <div key={id}>{text}</div>)}
    </div>}
  </StudioJobsContext.Provider>;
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

export function useStudioJobHistory(projectId: string | null) {
  return useQuery<StudioJobEvent[]>({ queryKey: historyKey(projectId), queryFn: skipToken });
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
        }
      } while (live);
    })().catch((thrown: unknown) => { if (!signal.aborted) setError(thrown); });
    return () => controller.abort();
  }, [jobId, live, attempt, shown]);
  const earlier = useCallback(async () => {
    const first = read.current;
    if (first === null || first.start === 0 || reading.current) return;
    reading.current = true;
    const start = Math.max(0, first.start - LOG_PAGE);
    try {
      const before = await fetchStudioJobLog(jobId, { start, limit: first.start - start });
      const current = read.current!;
      if (before.end === current.start) shown({ ...current, text: before.text + current.text, start: before.start });
    } catch (thrown) {
      setError(thrown);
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
    async resume(jobId: string, until?: number) {
      const key = JSON.stringify([jobId, until]);
      const token = resumeTokens.current.get(key) ?? crypto.randomUUID();
      resumeTokens.current.set(key, token);
      const result = await resumeStudioJob(jobId, token, until);
      resumeTokens.current.delete(key);
      return result;
    },
  }), [refresh, acknowledge]);
}
