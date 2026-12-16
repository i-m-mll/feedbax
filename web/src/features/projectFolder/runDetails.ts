import { useCallback, useMemo, useRef, useState } from 'react';
import { useQueries } from '@tanstack/react-query';
import { fetchRunDetails } from '@/api/jobs';
import type { StudioSavedTrainKey } from '@/generated/studioContracts';
import { ofShare, savedRunId, sharesOf } from './planShares';
import { resultsRead, withRunDetails, type RunDetail, type ShownEvaluationRow, type ShownPlan } from './shownPlan';

interface Batch {
  readonly asked: { readonly key: StudioSavedTrainKey; readonly signal: AbortSignal }[];
  readonly reply: Promise<ReadonlyMap<string, RunDetail>>;
}

/** The reads of each project's revision asked since the last was sent, which are sent together as one. */
const batches = new Map<string, Batch>();

/** A signal that aborts once every one of `signals` has. */
function allAborted(signals: readonly AbortSignal[]) {
  const all = new AbortController();
  let left = signals.length;
  for (const signal of signals) signal.addEventListener('abort', () => { if (!--left) all.abort(); }, { once: true });
  return all.signal;
}

/**
 * The detail of the run `key`, until `signal` aborts. Reads asked together are one request, which carries those still
 * wanted when it is sent, and is aborted once none of them is.
 */
export function readDetail(project: string, revision: string, key: StudioSavedTrainKey, signal: AbortSignal): Promise<RunDetail> {
  const id = JSON.stringify([project, revision]);
  let batch = batches.get(id);
  if (!batch) {
    const asked: Batch['asked'] = [];
    const reply = new Promise<void>((sent) => setTimeout(sent)).then(async () => {
      batches.delete(id);
      const wanted = asked.filter((read) => !read.signal.aborted);
      if (!wanted.length) return new Map();
      const { runs, notices = [] } = await fetchRunDetails(project, { revision, keys: wanted.map((read) => read.key) },
        allAborted(wanted.map((read) => read.signal)));
      return new Map(runs.map((run) => [savedRunId(run.key), { run, notices }]));
    });
    batches.set(id, batch = { asked, reply });
  }
  batch.asked.push({ key, signal });
  return batch.reply.then((runs) => {
    signal.throwIfAborted();
    const detail = runs.get(savedRunId(key));
    if (!detail) throw new Error(`The reply has no detail of run ${savedRunId(key)}.`);
    return detail;
  });
}

/** Whether an Evaluate run's row has anything whose detail can be read: a result, a previous one, or an attempt. */
const recorded = (row: ShownEvaluationRow) => resultsRead(row) && (!!row.result || !!row.previous || row.status !== 'not_run');

/**
 * Each run of a step whose results have a detail, by run ID, with the results the detail is of, which an earlier read
 * of the same results still describes: the job IDs of its results, and an Evaluate run's status, which its bound Best
 * subject follows.
 */
const detailedRunsOf = ofShare(({ rows, map }) => {
  const runs = new Map<string, { key: StudioSavedTrainKey; results: (string | null)[]; asked: boolean }>();
  const add = (key: StudioSavedTrainKey, results: (string | null)[], asked = results.some(Boolean)) => {
    const id = savedRunId(key);
    const run = runs.get(id);
    runs.set(id, { key, results: [...run?.results ?? [], ...results], asked: asked || !!run?.asked });
  };
  for (const row of rows) if (resultsRead(row)) add(row.key, [row.result?.job_id ?? null]);
  for (const row of map.rows) if (resultsRead(row) && row.light) add(row.key, [row.light.result?.job_id ?? null]);
  for (const row of map.evaluations) {
    if (recorded(row)) add(row.key, [row.status ?? null, row.result?.job_id ?? null, row.previous?.job_id ?? null], true);
  }
  for (const element of map.analysis_elements) {
    add(element.key, element.requests.map((request) => resultsRead(request) ? request.result?.job_id ?? null : null));
  }
  return [...runs].flatMap(([id, { key, results, asked }]) =>
    asked ? [[id, { key, results: JSON.stringify(results) }] as const] : []);
});

const detailedRuns = (plan: ShownPlan | undefined): ReadonlyMap<string, { key: StudioSavedTrainKey; results: string }> =>
  new Map(plan ? [...sharesOf(plan).steps.values()].flatMap(detailedRunsOf) : []);

const noRuns: ReadonlySet<string> = new Set();

const sameRuns = (held: ReadonlySet<string>, runs: Iterable<string>) => {
  const now = new Set(runs);
  return now.size === held.size && [...now].every((id) => held.has(id)) ? held : now;
};

/**
 * The detail of the runs of `plan` that are shown, which the window map does not carry: the notice of each result made
 * differently from now, and what each Evaluate result recorded and the Best subject each Evaluate run is bound to.
 * `show` names runs as they are shown, by run ID, and returns what ends their showing. A run is read while it is
 * shown, again when its results change, and not while it is not shown; a detail once read stays drawn for as long as
 * its run has the same results.
 */
export function useRunDetails(project: string, plan: ShownPlan | undefined) {
  const showing = useRef(new Map<string, number>());
  const [runs, setRuns] = useState(noRuns);
  const show = useCallback((ids: readonly string[]) => {
    const unique = [...new Set(ids)];
    for (const id of unique) showing.current.set(id, (showing.current.get(id) ?? 0) + 1);
    setRuns((held) => sameRuns(held, showing.current.keys()));
    return () => {
      for (const id of unique) {
        const count = showing.current.get(id)! - 1;
        if (count) showing.current.set(id, count);
        else showing.current.delete(id);
      }
      setRuns((held) => sameRuns(held, showing.current.keys()));
    };
  }, []);
  const detailed = useMemo(() => detailedRuns(plan), [plan]);
  const asked = useMemo(() => [...detailed].filter(([id]) => runs.has(id)), [detailed, runs]);
  const revision = plan?.revision;
  const reads = useQueries({ queries: asked.map(([id, { key, results }]) => ({
    queryKey: ['run-detail', project, revision, id, results],
    queryFn: ({ signal }: { signal: AbortSignal }) => readDetail(project, revision!, key, signal),
    staleTime: Infinity,
  })) });
  const kept = useRef(new Map<string, { readonly project: string; readonly results: string; readonly detail: RunDetail }>());
  const read = reads.map(({ data }) => data);
  const version = reads.map(({ dataUpdatedAt }) => dataUpdatedAt).join();
  const details = useMemo(() => {
    asked.forEach(([id, { results }], index) => {
      const detail = read[index];
      if (detail) kept.current.set(id, { project, results, detail });
    });
    const held = new Map<string, RunDetail>();
    for (const [id, last] of kept.current) {
      if (last.project === project && last.results === detailed.get(id)?.results) held.set(id, last.detail);
    }
    return held;
    // `version` changes exactly when one of `read` does.
  }, [asked, version, detailed, project]);
  const shown = useMemo(() => plan && withRunDetails(plan, details), [plan, details]);
  return { detailed: shown, show };
}
