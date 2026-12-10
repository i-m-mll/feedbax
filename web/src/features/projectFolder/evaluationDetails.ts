import { useCallback, useMemo, useRef, useState } from 'react';
import { useQueries } from '@tanstack/react-query';
import { fetchEvaluationDetails } from '@/api/jobs';
import type { StudioEvaluationRunDetail, StudioSavedTrainKey } from '@/generated/studioContracts';
import { savedRunId } from './projectWindowPlan';
import { resultsRead, withEvaluationDetails, type ShownEvaluationRow, type ShownPlan } from './shownPlan';

interface Batch {
  readonly keys: StudioSavedTrainKey[];
  readonly reply: Promise<ReadonlyMap<string, StudioEvaluationRunDetail>>;
}

/** The reads of each project's revision asked since the last was sent, which are sent together as one. */
const batches = new Map<string, Batch>();

function readDetail(project: string, revision: string, key: StudioSavedTrainKey): Promise<StudioEvaluationRunDetail> {
  const id = JSON.stringify([project, revision]);
  let batch = batches.get(id);
  if (!batch) {
    const keys: StudioSavedTrainKey[] = [];
    const reply = new Promise<void>((sent) => setTimeout(sent)).then(async () => {
      batches.delete(id);
      const { runs } = await fetchEvaluationDetails(project, { revision, keys });
      return new Map(runs.map((run) => [savedRunId(run.key), run]));
    });
    batches.set(id, batch = { keys, reply });
  }
  batch.keys.push(key);
  return batch.reply.then((runs) => {
    const run = runs.get(savedRunId(key));
    if (!run) throw new Error(`The reply has no detail of run ${savedRunId(key)}.`);
    return run;
  });
}

/** Whether a run's row has anything whose detail can be read: a result, a previous one, or an attempt. */
const recorded = (row: ShownEvaluationRow) => resultsRead(row) && (!!row.result || !!row.previous || row.status !== 'not_run');

/** The results a detail is of, which an earlier read of the same results still describes. */
const resultsOf = (row: ShownEvaluationRow) => JSON.stringify([row.result?.job_id ?? null, row.previous?.job_id ?? null]);

const noRuns: ReadonlySet<string> = new Set();

const sameRuns = (held: ReadonlySet<string>, runs: Iterable<string>) => {
  const now = new Set(runs);
  return now.size === held.size && [...now].every((id) => held.has(id)) ? held : now;
};

/**
 * The detail of the Evaluate runs of `plan` that are shown, which the window map does not carry: what each result
 * recorded and the Best subject each run is bound to. `show` names runs as they are shown, by run ID, and returns what
 * ends their showing. A run is read while it is shown, again when its row's status or results change, and not while
 * it is not shown; a detail once read stays drawn for as long as its row has the same results.
 */
export function useEvaluationDetails(project: string, plan: ShownPlan | undefined) {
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
  const asked = useMemo(() => plan?.window_map?.evaluations?.filter((row) =>
    runs.has(savedRunId(row.key)) && recorded(row)) ?? [], [plan, runs]);
  const revision = plan?.revision;
  const reads = useQueries({ queries: asked.map((row) => ({
    queryKey: ['evaluation-detail', project, revision, savedRunId(row.key), row.status, resultsOf(row)],
    queryFn: () => readDetail(project, revision!, row.key),
    staleTime: Infinity,
  })) });
  const kept = useRef(new Map<string, { readonly results: string; readonly detail: StudioEvaluationRunDetail }>());
  const read = reads.map(({ data }) => data);
  const version = reads.map(({ dataUpdatedAt }) => dataUpdatedAt).join();
  const details = useMemo(() => {
    asked.forEach((row, index) => {
      const detail = read[index];
      if (detail) kept.current.set(JSON.stringify([project, savedRunId(row.key)]), { results: resultsOf(row), detail });
    });
    const held = new Map<string, StudioEvaluationRunDetail>();
    for (const row of plan?.window_map?.evaluations ?? []) {
      const id = savedRunId(row.key);
      const last = kept.current.get(JSON.stringify([project, id]));
      if (last?.results === resultsOf(row)) held.set(id, last.detail);
    }
    return held;
    // `version` changes exactly when one of `read` does.
  }, [asked, version, plan, project]);
  const detailed = useMemo(() => plan && withEvaluationDetails(plan, details), [plan, details]);
  return { detailed, show };
}
