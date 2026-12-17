import { useEffect, useRef, useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { dismissSideRun, fetchSideRuns, launchSideRun, promoteSideRun, rerunSideRun, sideRunRefusal } from '@/api/jobs';
import { refusalMessage } from '@/api/request';
import { StudioRunProgress, StudioRunCompleted, StudioRunStatus } from '@/components/activity/StudioRunStatus';
import { studioAccessibleName, studioName, studioProblemDetail, studioReason } from '@/components/activity/studioVocabulary';
import { Button } from '@/components/ui/Button';
import { Dialog } from '@/components/ui/Dialog';
import { Section } from '@/components/ui/Section';
import { TextField } from '@/components/ui/TextField';
import { CommandContextMenu } from '@/components/pipeline/CommandContextMenu';
import { InspectorRow } from '@/components/pipeline/StudioRuns';
import type { PlanRunView, PlanStepView } from '@/features/pipeline/planView';
import { selectStep, selectRun, type PipelineSelectionState } from '@/features/pipeline/selection';
import { bindStudioCommand, jobAllowsCommand, type StudioCommand } from '@/features/projectWindow/studioCommands';
import type { Reads } from '@/features/projectWindow/heldGestures';
import {
  stepKinds, type JobProgress, type LongReason, type RunsUnconfirmed, type PatchValue, type StudioActivityJob, type StudioJobSubmission, type StudioSavedTrainAttempt,
  type StudioSavedTrainKey, type StudioSavedTrainRow, type StudioSideRun, type StudioUnreadableJob,
} from '@/generated/studioContracts';
import { StudioName } from '@/help/StudioName';
import type { focusedResult } from './SavedResults';
import type { ProjectEditController } from './projectEditController';
import { savedRunKey } from './projectWindowPlan';
import { savedRunId } from './planShares';
import type { Refusal } from './refusals';
import { jsonPointerPath, StudioTrainAuthoringForm, type CollectedValue } from './StudioTrainAuthoringForm';

/** The statuses of an attempt that Dismiss waits for, as the Service refuses them. */
const live = new Set<StudioSideRun['status']>(['queued', 'waiting', 'starting', 'running', 'stopping']);

/** A run the user is asked to confirm, with why it is long when the Service found it so. */
export interface LongRun {
  readonly id: string;
  readonly reason?: LongReason;
}

export function longRuns({ runs, reasons }: RunsUnconfirmed): LongRun[] {
  return runs.map((key, index) => ({ id: savedRunId(key), reason: reasons[index] }));
}

/** A side run as its line, its Inspector and its commands show it. */
export interface SideRunLine {
  readonly sideRun: StudioSideRun;
  /** Its note, else its changes. */
  readonly text: string;
  readonly changes: readonly string[];
  /** The label of the run it was launched from; none when the step no longer has that run. */
  readonly from?: string;
  readonly status: StudioSideRun['status'];
  readonly progress?: JobProgress;
  /** Its attempts the window follows, oldest first. */
  readonly attempts: readonly StudioActivityJob[];
  /** Its latest attempt, the one the window follows or else the listed one, as its commands read it. */
  readonly latest?: Pick<StudioActivityJob, 'job_id' | 'allowed_actions'>;
  /** Whether the latest attempt is an earlier job the window has yet to receive. */
  readonly awaited: boolean;
  /** Whether the read of the latest attempt failed, so the window has no row of it. */
  readonly unreadable: boolean;
  /** Why the last gesture on it was refused. */
  readonly reason?: string;
}

/**
 * Each side run of `step` as shown: status and progress from its latest attempt the window follows, else as listed.
 * While `earlier` jobs are still to come, a listed attempt the window does not hold is one of them, unless its read
 * failed and it is one of `unreadable`.
 * `describe` writes a side run's changes as the exceptions list writes them.
 */
export function sideRunLines({ sideRuns, step, jobs, unreadable = [], earlier = 0, describe, refusal }: {
  sideRuns: readonly StudioSideRun[];
  step: PlanStepView;
  jobs: readonly StudioActivityJob[];
  unreadable?: readonly StudioUnreadableJob[];
  earlier?: number;
  describe: (patches: Readonly<Record<string, PatchValue>>) => readonly string[];
  refusal?: Refusal;
}): SideRunLine[] {
  return sideRuns.map((sideRun) => {
    const attempts = jobs.filter(({ run_key }) => run_key === sideRun.run_key)
      .sort((first, second) => first.submitted_at_ms - second.submitted_at_ms);
    const followed = attempts.at(-1);
    const missing = sideRun.job_id != null && !attempts.some(({ job_id }) => job_id === sideRun.job_id)
      && !(followed && live.has(followed.status));
    const unread = missing && unreadable.some(({ job_id }) => job_id === sideRun.job_id);
    const awaited = missing && !unread && earlier > 0;
    const latest = awaited || unread ? undefined : followed;
    const listed = sideRun.job_id != null ? { job_id: sideRun.job_id, allowed_actions: sideRun.allowed_actions ?? [] } : undefined;
    const changes = describe(sideRun.patches);
    const from = step.runs.find(({ id }) => savedRunKey(id).row === sideRun.row)?.label;
    return {
      sideRun, changes, attempts, awaited, unreadable: unread, ...(latest ?? listed) && { latest: latest ?? listed }, ...from !== undefined && { from },
      text: sideRun.note ?? changes.join(' · '),
      status: latest?.status ?? sideRun.status,
      ...(latest?.progress ?? sideRun.progress) && { progress: (latest?.progress ?? sideRun.progress)! },
      ...refusal?.kind === 'sideRun' && refusal.id === sideRun.id && { reason: refusal.reason },
    };
  });
}

/**
 * Run with Changes on `run`, the one selected run, and Promote and Dismiss on `chosen`, the selected side run. Run with
 * Changes waits for what it `reads` of the step.
 */
export function sideRunCommands({ step, run, chosen, applies, reads, open, promote, dismiss }: {
  step: PlanStepView | undefined;
  run: PlanRunView | undefined;
  chosen: SideRunLine | undefined;
  applies: boolean;
  reads?: Reads;
  open: (run: PlanRunView) => void;
  promote: (line: SideRunLine) => void;
  dismiss: (line: SideRunLine) => void;
}) {
  return {
    runWithChanges: step?.kind === 'train' ? bindStudioCommand('runWithChanges', () => { if (run) open(run); }, {
      enabled: applies && !!run, reads, instance: step.id,
    }) : undefined,
    promoteSideRun: chosen && bindStudioCommand('promoteSideRun', () => promote(chosen), {
      enabled: applies, instance: chosen.sideRun.id,
      reason: chosen.from === undefined ? studioName('removedRun') : undefined,
    }),
    dismissSideRun: chosen && bindStudioCommand('dismissSideRun', () => dismiss(chosen), {
      enabled: applies, instance: chosen.sideRun.id,
      reason: live.has(chosen.status) ? studioReason('live', studioName('sideRun')) : undefined,
    }),
  };
}

/** The line's text and the run it was launched from, as its button's accessible name reads them. */
function lineName(line: SideRunLine) {
  return [line.text, line.from ?? studioName('removedRun')].join(' · ');
}

/** The step's side runs, one line each; pressed, a line selects its side run. */
export function SideRunsSection({ lines, chosen, onChoose, menu }: {
  lines: readonly SideRunLine[];
  chosen?: string;
  onChoose: (line: SideRunLine) => void;
  menu?: (line: SideRunLine) => readonly StudioCommand[];
}) {
  if (!lines.length) return null;
  return <Section level="group" name={studioName('sideRuns')} help="sideRuns" className="mt-3" bodyClassName="grid gap-px">
    <ul aria-label={studioName('sideRuns')} className="grid gap-px">
      {lines.map((line) => <li key={line.sideRun.id} data-side-run={line.sideRun.id}>
        <CommandContextMenu commands={menu && (() => menu(line))} onOpen={() => onChoose(line)} trigger={
          <Button variant="ghost" size="content" pressed={line.sideRun.id === chosen} aria-label={studioAccessibleName('sideRun', lineName(line))}
            aria-description={line.reason} className="flex w-full min-w-0 items-center gap-2 px-control-inline py-1 text-left"
            onClick={() => onChoose(line)}>
            <span className="min-w-0 truncate">{line.text}</span>
            <span className="shrink-0 text-shell-muted">{line.from ?? <StudioName id="removedRun" />}</span>
            <span className="ms-auto flex shrink-0 items-center gap-2">
              <SideRunProgress line={line} />
              <StudioRunStatus status={line.reason ? 'cannot_run' : line.status} />
            </span>
          </Button>} />
      </li>)}
    </ul>
  </Section>;
}

function SideRunProgress({ line: { status, progress } }: { line: SideRunLine }) {
  if (status === 'running' || status === 'stopped') return <StudioRunProgress progress={progress} live={status === 'running'} />;
  return status === 'succeeded' && progress ? <StudioRunCompleted progress={progress} /> : null;
}

/** The Inspector of a selected side run: its changes, its note, the run it was launched from, and its status. */
export function SideRunInspector({ line, onChooseRun }: { line: SideRunLine; onChooseRun?: () => void }) {
  return <div className="grid min-w-0 content-start gap-2 text-sm [overflow-wrap:anywhere]">
    <div className="flex min-w-0 flex-wrap items-center gap-x-3 gap-y-1">
      <h3 className="min-w-0 break-words font-semibold">{studioAccessibleName('sideRun', `· ${line.text}`)}</h3>
      <StudioRunStatus status={line.reason ? 'cannot_run' : line.status} />
      <SideRunProgress line={line} />
    </div>
    {line.reason && <p className="text-xs text-shell-muted">{line.reason}</p>}
    <ul aria-label={studioName('changes')} className="text-xs">
      {line.changes.map((change) => <li key={change} className="break-words">{change}</li>)}
    </ul>
    <div className="grid gap-px border-t border-shell-divider pt-1">
      <InspectorRow onClick={line.from === undefined ? undefined : onChooseRun}>
        <span className="text-shell-muted"><StudioName id="madeFrom" /></span>{' · '}
        {line.from ?? <StudioName id="removedRun" />}
      </InspectorRow>
    </div>
  </div>;
}

/** The result of a side run as Results shows a run's: its attempts the window follows, as one row of their own. */
export function sideRunResult(line: SideRunLine): ReturnType<typeof focusedResult> {
  const attempts = line.attempts.map((job): StudioSavedTrainAttempt => ({
    job_id: job.job_id, status: job.status, target: job.target, allowed_actions: job.allowed_actions, reason: job.reason ?? null, progress: job.progress ?? null,
    successful_receipt: job.status === 'succeeded' ? job.outcome?.receipt ?? null : null,
    continues: job.continues ?? null, checkpoint_source: null, guard: job.outcome?.error?.guard ?? null,
  }));
  const [variant, step, row] = JSON.parse(line.sideRun.run_key) as [string, string, string];
  const shown: StudioSavedTrainRow = {
    key: { variant, step, row }, name: line.text, label: null, request_id: line.sideRun.request_id, attempts,
    status: line.status, reason: null, result: null, previous: null, change: null,
  };
  return { row: shown, attempt: attempts.at(-1), scene: [], evaluation: undefined, unread: false };
}

/** What Run with Changes is gathering: the run, the changes by the anchor of each field, the note, and a refusal. */
interface Launching {
  readonly run: StudioSavedTrainKey;
  readonly label: string;
  readonly values: ReadonlyMap<string, CollectedValue>;
  readonly note: string;
  /** The Service's refusal of the last launch, on the change at `anchor` when it names one. */
  readonly refusal?: { readonly anchor?: string; readonly reason: string };
}

/** A patch path as the anchor of the field it changes. */
const anchorOf = (path: string) => '/' + path.split('.').map((part) => part.replace(/~/g, '~0').replace(/\//g, '~1')).join('/');

type Perform = (work: () => Promise<void>, refuse?: (reason: string) => Refusal | undefined) => Promise<void> | void;

export interface SideRunInputs {
  readonly editor: ProjectEditController;
  readonly project: string;
  /** The shown step. */
  readonly step: PlanStepView | undefined;
  /** Whether the step's Runs view is shown, which alone reads its side runs. */
  readonly shown: boolean;
  readonly state: PipelineSelectionState;
  select(state: PipelineSelectionState): void;
  readonly jobs: readonly StudioActivityJob[];
  /** How many of the window's jobs are still to come. */
  readonly earlier: number;
  /** The jobs whose read failed. */
  readonly unreadable: readonly StudioUnreadableJob[];
  readonly applies: boolean;
  /** What Run with Changes reads of the step, for which it waits. */
  readonly reads?: Reads;
  /** The one selected run, which Run with Changes runs. */
  readonly run: PlanRunView | undefined;
  readonly busy: boolean;
  readonly refusal?: Refusal;
  readonly perform: Perform;
  /** Asks about the long runs a refusal names, then calls `start` with the runs, by ID, confirmed before and now. */
  confirmLong(refusal: RunsUnconfirmed, confirmed: readonly string[], start: (confirmed: readonly string[]) => void): void;
  stop(attempts: readonly { job_id: string; run: string }[], mode: 'checkpoint' | 'force'): void;
  /** Resumes the attempt `jobId` of `sideRun`, naming the row the side run was launched from. */
  resume(jobId: string, sideRun: StudioSideRun): Promise<unknown>;
  refresh(): void;
  /** Writes a side run's changes as the exceptions list writes them. */
  describe(patches: Readonly<Record<string, PatchValue>>): readonly string[];
  /** Shows the Results of the selection. */
  openResults(): void;
}

/** The step's side runs: their section, the selected one's Inspector, Results and commands, and Run with Changes.
 * A Train or Evaluate step's side runs are listed; Run with Changes is a Train run's only, since Results does not yet
 * draw an Evaluate side run's result. */
export function useSideRuns(inputs: SideRunInputs) {
  const { editor, project, step, shown, state, jobs, applies, perform } = inputs;
  const queries = useQueryClient();
  const kind = !!step && stepKinds[step.kind].side_runs;
  /** The side runs' attempts the window follows; a change of their status reads the listing again. */
  const prefix = step && JSON.stringify(['~', step.id]).slice(0, -1) + ',';
  const followed = prefix ? jobs.filter(({ run_key }) => run_key.startsWith(prefix)).map(({ job_id, status }) => [job_id, status]) : [];
  const listing = useQuery({
    queryKey: ['side-runs', project, step?.id, followed],
    queryFn: ({ signal }) => fetchSideRuns(project, step!.id, signal),
    enabled: shown && kind,
    placeholderData: (previous) => previous,
  });
  const refreshListing = () => queries.invalidateQueries({ queryKey: ['side-runs', project] });
  const lines = step && listing.data ? sideRunLines({
    sideRuns: listing.data.side_runs.filter(({ step: id }) => id === step.id), step, jobs, unreadable: inputs.unreadable, earlier: inputs.earlier, describe: inputs.describe, refusal: inputs.refusal,
  }) : [];
  /** The selected side run, while the selection is the one choosing it made. */
  const [chosenId, setChosenId] = useState<string>();
  const armed = useRef(false);
  useEffect(() => {
    if (armed.current) armed.current = false;
    else setChosenId(undefined);
  }, [state.selection]);
  const chosen = lines.find(({ sideRun }) => sideRun.id === chosenId);
  function choose(line: SideRunLine) {
    if (!step) return;
    const next = selectStep(state, step.id);
    armed.current = JSON.stringify(next.selection) !== JSON.stringify(state.selection);
    inputs.select(next);
    setChosenId(line.sideRun.id);
  }
  const [launching, setLaunching] = useState<Launching>();
  const submission = useRef<{ intent: string; token: string }>(undefined);
  const token = (intent: unknown[]) => {
    const key = JSON.stringify(intent);
    const reused = submission.current?.intent === key ? submission.current.token : crypto.randomUUID();
    submission.current = { intent: key, token: reused };
    return reused;
  };
  const refuse = (id: string) => (reason: string): Refusal => ({ kind: 'sideRun', id, reason });

  /** Admitted: the window follows the attempt and the listing is read again; answers the reason of a rejected attempt. */
  function admitted(result: StudioJobSubmission) {
    submission.current = undefined;
    inputs.refresh();
    void refreshListing();
    const reason = result.items.find(({ disposition, reason }) => disposition === 'rejected' && reason)?.reason;
    return typeof reason === 'string' || reason == null ? reason ?? undefined : refusalMessage([reason]);
  }

  function launch(gathered: Launching, confirmed: readonly string[] = []) {
    const patches = Object.fromEntries([...gathered.values].map(([anchor, { value }]) => [jsonPointerPath(anchor), { value }]));
    const note = gathered.note.trim();
    void perform(async () => {
      const revision = await editor.flush();
      const start = confirmed.map(savedRunKey);
      try {
        const answer = await launchSideRun(project, {
          revision, run: gathered.run, patches, ...note && { note },
          token: token([revision, gathered.run, patches, note, start]), confirmed: start,
        });
        if (answer.refused) {
          inputs.confirmLong(answer.refusal, confirmed, (runs) => launch(gathered, runs));
          return;
        }
        const { id, submission: result } = answer.answer;
        const reason = admitted(result);
        if (reason) {
          setLaunching({ ...gathered, refusal: { reason } });
          return;
        }
        setLaunching(undefined);
        armed.current = false;
        setChosenId(id);
      } catch (error) {
        const refused = sideRunRefusal(error);
        if (!refused) throw error;
        const anchor = refused.at?.path ? anchorOf(refused.at.path) : undefined;
        setLaunching({ ...gathered, refusal: { ...anchor && gathered.values.has(anchor) && { anchor }, reason: studioProblemDetail(refused) } });
      }
    });
  }

  function rerun(line: SideRunLine, confirmed: readonly string[] = []) {
    const { id } = line.sideRun;
    void perform(async () => {
      const start = confirmed.map(savedRunKey);
      const answer = await rerunSideRun(project, id, { token: token(['rerun', id, start]), confirmed: start });
      if (answer.refused) {
        inputs.confirmLong(answer.refusal, confirmed, (runs) => rerun(line, runs));
        return;
      }
      const reason = admitted(answer.answer.submission);
      if (reason) throw new Error(reason);
    }, refuse(id));
  }

  function promote(line: SideRunLine) {
    const { id, step: stepId } = line.sideRun;
    void perform(async () => {
      const promoted = await editor.publishingCommand(studioAccessibleName('promoteSideRun', line.text), async (before) => {
        const outcome = await promoteSideRun(project, id, before.revision);
        return { outcome, members: outcome.members };
      });
      void refreshListing();
      inputs.select(selectRun(state, { stepId, runId: savedRunId(promoted.run) }));
    }, refuse(id));
  }

  function dismiss(line: SideRunLine) {
    const { id } = line.sideRun;
    void perform(async () => {
      await dismissSideRun(project, id);
      await refreshListing();
    }, refuse(id));
  }

  const { runWithChanges, promoteSideRun: promoteCommand, dismissSideRun: dismissCommand } = sideRunCommands({
    step, run: inputs.run, chosen, applies, reads: inputs.reads,
    open: (run) => setLaunching({ run: savedRunKey(run.id), label: run.label, values: new Map(), note: '' }),
    promote, dismiss,
  });

  /** Open Run, Rerun, Stop, Force Stop and Resume on the selected side run, through its request and attempts. */
  function runCommands(line: SideRunLine): StudioCommand[] {
    const job = line.latest;
    const instance = line.sideRun.id;
    return [
      bindStudioCommand('run', () => rerun(line), { name: 'rerun', enabled: applies, instance }),
      ...(['stop', 'forceStop'] as const).flatMap((id) => {
        const allowed = !!job && jobAllowsCommand(job, id);
        if (!allowed && id === 'forceStop') return [];
        return [bindStudioCommand(id, () => inputs.stop(
          [{ job_id: job!.job_id, run: line.sideRun.run_key }], id === 'stop' ? 'checkpoint' : 'force',
        ), { enabled: allowed, instance })];
      }),
      ...job && jobAllowsCommand(job, 'resume') ? [bindStudioCommand('resume', () => {
        void perform(async () => { await inputs.resume(job.job_id, line.sideRun); }, refuse(line.sideRun.id));
      }, { instance })] : [],
      bindStudioCommand('openRun', line.unreadable ? () => {
        void perform(async () => { throw new Error(studioReason('unreadable', line.text)); }, refuse(line.sideRun.id));
      } : inputs.openResults, {
        enabled: line.attempts.length > 0 || line.awaited || line.unreadable, awaits: line.awaited, instance,
      }),
    ];
  }
  const menu = (line: SideRunLine) => [
    ...runCommands(line),
    ...[sideRunCommands({ step, run: undefined, chosen: line, applies, promote, dismiss, open: () => {} })]
      .flatMap(({ promoteSideRun: first, dismissSideRun: second }) => [first!, second!]),
  ];

  const section = shown && kind ? <SideRunsSection lines={lines} chosen={chosen?.sideRun.id} onChoose={choose} menu={menu} /> : undefined;
  const dialog = launching && step && <RunWithChanges editor={editor} step={step} launching={launching} busy={inputs.busy}
    onChange={setLaunching} onLaunch={() => launch(launching)} onClose={() => setLaunching(undefined)} />;
  return {
    chosen, section, dialog,
    inspector: chosen && <SideRunInspector line={chosen} onChooseRun={() => {
      const run = step?.runs.find(({ id }) => savedRunKey(id).row === chosen.sideRun.row);
      if (step && run) inputs.select(selectRun(state, { stepId: step.id, runId: run.id }));
    }} />,
    result: chosen && sideRunResult(chosen),
    runWithChanges, runCommands: chosen && runCommands(chosen),
    /** Promote and Dismiss on the selected side run. */
    commands: [promoteCommand, dismissCommand].filter((command) => !!command),
    /** Run with Changes on a run of the Runs table's context menu. */
    runMenu: (runs: readonly PlanRunView[]) => step?.kind === 'train' && runs.length === 1 ? [bindStudioCommand('runWithChanges', () => {
      inputs.select(selectRun(state, { stepId: step.id, runId: runs[0].id }));
      setLaunching({ run: savedRunKey(runs[0].id), label: runs[0].label, values: new Map(), note: '' });
    }, { enabled: applies, reads: inputs.reads, instance: runs[0].id })] : [],
  };
}

/** Run with Changes: the step's own form for the run, gathering its edits as changes, and a note. */
function RunWithChanges({ editor, step, launching, busy, onChange, onLaunch, onClose }: {
  editor: ProjectEditController;
  step: PlanStepView;
  launching: Launching;
  busy: boolean;
  onChange: (next: Launching) => void;
  onLaunch: () => void;
  onClose: () => void;
}) {
  const { run, values, note, refusal } = launching;
  const runId = savedRunId(run);
  const fieldReason = refusal?.anchor !== undefined ? new Map([[refusal.anchor, refusal.reason]]) : undefined;
  return <Dialog ariaLabel={studioAccessibleName('runWithChanges', launching.label)} manageFocus
    onClose={() => { if (!busy) onClose(); }} panelClassName="grid w-[min(34rem,92vw)] gap-3">
    <h2 className="font-semibold">{studioAccessibleName('runWithChanges', `· ${launching.label}`)}</h2>
    <div className="max-h-[60vh] min-h-0 overflow-auto">
      <StudioTrainAuthoringForm editor={editor} stepId={run.step} run={run} step={step} fieldRows={[run.row]}
        selection={{ kind: 'rows', stepId: run.step, runIds: [runId] }} reasons={fieldReason}
        collect={{
          values,
          change: (anchor, value) => {
            const next = new Map(values);
            if (value) next.set(anchor, value);
            else next.delete(anchor);
            onChange({ ...launching, values: next, refusal: undefined });
          },
        }} />
    </div>
    <label className="grid gap-1">
      <StudioName id="note" />
      <TextField value={note} onValueChange={(text) => onChange({ ...launching, note: text })} />
    </label>
    {refusal && refusal.anchor === undefined && <p role="alert" className="text-sm">{refusal.reason}</p>}
    <Button className="justify-self-end" disabled={!values.size || busy} onClick={onLaunch}>
      <StudioName id="runWithChanges" />
    </Button>
  </Dialog>;
}
