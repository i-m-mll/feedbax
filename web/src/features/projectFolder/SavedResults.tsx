import { useState, type ReactNode } from 'react';
import { resultsRead, type ShownPlan } from './shownPlan';
import { StudioRegion, useRegionPending, type StudioRegionState } from '@/components/activity/StudioRegion';
import { StudioTrainResults, type TrainMetricResult } from '@/components/activity/StudioTrainResults';
import { studioName, studioReason } from '@/components/activity/studioVocabulary';
import { Button } from '@/components/ui/Button';
import { Section } from '@/components/ui/Section';
import type { ModelOrigin, StudioPlannedOutput, StudioSavedTrainRow as SavedRow } from '@/generated/studioContracts';
import { ResultOutputs } from './EvaluateOutputs';
import { savedRunId } from './projectWindowPlan';
import { StudioEvaluationResults } from './StudioEvaluationResults';
import { ChangeRow } from '@/features/projectWindow/StudioProblems';
import { StudioName } from '@/help/StudioName';

function ResultDetail({ name, result }: { name: 'currentResult' | 'previousResult'; result: NonNullable<SavedRow['result']> }) {
  const [copyError, setCopyError] = useState(false);
  return <section aria-label={studioName(name)} className="min-w-0">
    <h3 className="font-medium"><StudioName id={name} /></h3>
    {result.progress && <dl className="space-y-1">
      <div><dt><StudioName id="updates" /></dt><dd>{result.progress.completed}</dd></div>
    </dl>}
    <Button onClick={async () => {
      setCopyError(false);
      try {
        await navigator.clipboard.writeText(JSON.stringify(result, null, 2));
      } catch {
        setCopyError(true);
      }
    }}><StudioName id="copyDetails" /></Button>
    {copyError && <p role="alert">{studioReason('copyFailed', studioName('details'))}</p>}
  </section>;
}

/**
 * The run the Results show, read from one plan: the focused row of the step, or its only row, with its chosen or
 * latest attempt, the step's evaluations among the targeted runs, and the one of them in focus. While the results of
 * the run in focus are unread, `unread` says so and it has no row or evaluation.
 */
export function focusedResult(source: ShownPlan | undefined, stepId: string | undefined, focusRunId: string | null | undefined,
  runIds: ReadonlySet<string>, chosen: { runId: string; jobId: string } | undefined) {
  const rows = source?.rows.filter(({ key }) => key.step === stepId) ?? [];
  const trained = rows.find(({ key }) => savedRunId(key) === focusRunId) ?? (rows.length === 1 ? rows[0] : undefined);
  const row = trained && resultsRead(trained) ? trained : undefined;
  const selectedAttempt = row && chosen?.runId === savedRunId(row.key)
    ? row.attempts.find(({ job_id }) => job_id === chosen.jobId) : undefined;
  const scene = source?.window_map?.evaluations?.filter(({ key }) => key.step === stepId && runIds.has(savedRunId(key))) ?? [];
  const evaluated = scene.find(({ key }) => savedRunId(key) === focusRunId) ?? (scene.length === 1 ? scene[0] : undefined);
  const evaluation = evaluated && resultsRead(evaluated) ? evaluated : undefined;
  const unread = !!trained && !row || !!evaluated && !evaluation;
  return { row, attempt: selectedAttempt ?? row?.attempts.at(-1), scene, evaluation, unread };
}

function TrainResults({ row, attempt, ...plot }: Omit<Parameters<typeof StudioTrainResults>[0], 'selection'> & {
  attempt: SavedRow['attempts'][number] | undefined;
}) {
  const [comparing, setComparing] = useState(false);
  const results: TrainMetricResult[] = [
    ...(row.result ? [{ name: 'currentResult', result: row.result } as const] : []),
    ...(row.previous ? [{ name: 'previousResult', result: row.previous } as const] : []),
  ];
  const selection = comparing && results.length ? { kind: 'results', results } as const
    : attempt ? { kind: 'attempt', attempt } as const : undefined;
  return (
    <>
      {selection && <StudioTrainResults {...plot} row={row} selection={selection} />}
      {results.length > 0 && <Section level="group" className="mt-3" bodyClassName="text-sm" open={comparing}
        onOpenChange={setComparing} name={studioName(results.length === 2 ? 'compareResults' : results[0].name)} help={results.length === 2 ? 'compareResults' : results[0].name}>
        {row.change && <ChangeRow change={row.change} />}
        <div className="mt-2 grid gap-3 sm:grid-cols-2">
          {results.map(({ name, result }) => <ResultDetail key={name} name={name} result={result} />)}
        </div>
      </Section>}
    </>
  );
}

/** How the model an evaluation rolled out was made, and the step that made it. */
function ModelOriginHeader({ origin, stepLabel, onShowStep }: {
  origin: ModelOrigin;
  stepLabel(step: string): string;
  onShowStep(step: string): void;
}) {
  const step = 'key' in origin ? origin.key.step : undefined;
  return <p className="flex gap-1 text-sm">
    <span><StudioName id={origin.kind} /></span>
    {step && <>{'·'}<Button variant="bare" size="content" className="underline-offset-2 hover:underline"
      onClick={() => onShowStep(step)}>{stepLabel(step)}</Button></>}
  </p>;
}

/**
 * The Results of the focused run in the plan on screen. Until a plan has been read they are loading; after that they
 * keep the plan on screen, marked pending while the shown revision's plan is read.
 */
export function SavedResults({ shown, current, failure, result, project, stopped, onReplay, outputs, stepLabel, onShowStep }: {
  /** The plan on screen, which is of an earlier revision while the shown revision's plan is read. */
  shown: ShownPlan | undefined;
  /** Whether `shown` is the plan of the shown revision. */
  current: boolean;
  failure?: StudioRegionState;
  /** The focused run, read from `shown` with `focusedResult`. */
  result: ReturnType<typeof focusedResult>;
  project: string;
  stopped?: ReactNode;
  onReplay(update: number): void;
  /** The outputs of the shown step as Plan names them. */
  outputs: readonly StudioPlannedOutput[];
  stepLabel(step: string): string;
  onShowStep(step: string): void;
}) {
  const region = useRegionPending(shown && !current ? 'earlier' : undefined);
  if (failure) return <StudioRegion state={failure} />;
  if (!shown || result.unread) return <StudioRegion state={{ kind: 'loading' }} />;
  const { row, attempt, evaluation } = result;
  const origin = evaluation?.result?.origin;
  const header = origin && <ModelOriginHeader origin={origin} stepLabel={stepLabel} onShowStep={onShowStep} />;
  const listed = evaluation?.result && outputs.length > 0 && <ResultOutputs project={project} run={evaluation.key}
    request={`${evaluation.result.job_id} ${evaluation.result.receipt.manifest_sha256} ${shown.revision}`} labels={outputs} stepLabel={stepLabel} />;
  if (evaluation?.checkpoint_series) return <div {...region}>
    {header}
    <StudioEvaluationResults evaluation={evaluation} stepName={stepLabel} onReplay={onReplay} />
    {listed}
  </div>;
  if (header || listed) return <div {...region}>{header}{listed}</div>;
  if (!row) return null;
  return <div {...region}>
    {stopped}
    <TrainResults key={savedRunId(row.key)} project={project} revision={shown.revision}
      evaluations={shown.window_map?.evaluations?.filter(resultsRead) ?? []} mapRows={shown.window_map?.rows.filter(resultsRead) ?? []}
      rows={shown.rows.filter(resultsRead)} row={row} attempt={attempt} stepName={stepLabel} />
  </div>;
}
