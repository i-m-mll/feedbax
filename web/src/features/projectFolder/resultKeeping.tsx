import { useQuery } from '@tanstack/react-query';
import { useCallback, useState, type ReactNode } from 'react';
import {
  holdResults, keepHeldResults, recomputeResults, removeKeptResults, resultKeepEdit,
} from '@/api/resultKeeping';
import { ApiRequestError } from '@/api/request';
import { studioBytes, studioFormat, studioName, studioReason } from '@/components/activity/studioVocabulary';
import { Button } from '@/components/ui/Button';
import { Checkbox } from '@/components/ui/Checkbox';
import { Dialog } from '@/components/ui/Dialog';
import { FieldRow } from '@/components/ui/FieldRow';
import type {
  ReadByHeavyStep, StudioJobSubmission, StudioKeptResults, StudioPlanElement, StudioPlanStep, StudioSavedLightResult, StudioSavedTrainKey,
} from '@/generated/studioContracts';
import { StudioName } from '@/help/StudioName';
import { bindStudioCommand, commandTip, type StudioCommand } from '@/features/projectWindow/studioCommands';
import type { ProjectEditController } from './projectEditController';

/** How often a window showing an output the Store does not keep renews its hold on it. */
const holdRenewal = 60_000;

/** Whether a planned Analyze step keeps the outputs of its operations that set nothing, as the plan says; kept while
 * the step is not planned. */
export function stepKeeps(step: Pick<StudioPlanStep, 'keep'> | undefined) {
  return step?.keep ?? true;
}

/** What a result shows where its size goes: the bytes it recorded, or Not kept once the Host has released them. */
export function resultSize(result: Pick<StudioSavedLightResult, 'size_bytes' | 'not_kept'>) {
  return result.not_kept ? studioName('notKept') : studioBytes(result.size_bytes);
}

/**
 * Keep Result or Stop Keeping Result on an Analyze node (`element`) or on an Analyze step: whichever changes `keeps`.
 * Stop Keeping Result is refused when invoked if a Train or Evaluate step reads the output.
 */
export function keepCommand({ keeps, applies, subject, instance, perform }: {
  keeps: boolean;
  applies: boolean;
  subject: string;
  instance: string;
  perform(keep: boolean): void;
}): StudioCommand {
  return keeps
    ? bindStudioCommand('stopKeepingResult', () => perform(false), { subject, instance, enabled: applies })
    : bindStudioCommand('keepResult', () => perform(true), { subject, instance, enabled: applies });
}

/** What Stop Keeping Result does with the kept results of the nodes it marks: remove them, leave them, or nothing. */
export type KeptResultsChoice = 'remove' | 'leave' | 'cancel';
export type AskKeptResults = (kept: StudioKeptResults) => Promise<KeptResultsChoice>;

/**
 * Saves whether the Store keeps `element`'s output, or with none the step's operations' that set nothing, as one Undo
 * entry; Keep Result then gives the Store the outputs the Host still holds. When Stop Keeping Result marks nodes with
 * kept results, `ask` chooses first: Remove Kept Results releases them once the mark is saved, all or none, and a
 * refusal leaves the mark saved and the results kept.
 */
export async function storeKeep(editor: ProjectEditController, { step, element, keep, chosen, name, stepLabel, ask, released }: {
  step: string;
  element?: string;
  keep: boolean;
  /** The steps an edit of a shared Analysis document is for. */
  chosen?: Iterable<string>;
  name: string;
  stepLabel(step: string): string;
  ask: AskKeptResults;
  /** Called once kept results are removed: the shown results changed with no new revision. */
  released(): void;
}) {
  const { project_id: project, revision } = editor.getSnapshot().saved;
  const edit = await resultKeepEdit(project, {
    revision, step, element: element ?? null, keep, chosen_steps: [...chosen ?? []],
  }).catch((cause: unknown) => {
    const reader = cause instanceof ApiRequestError
      ? cause.refusals.find((refusal): refusal is ReadByHeavyStep => refusal.code === 'read_by_heavy_step')?.reader.step : undefined;
    throw reader ? new Error(studioReason('readBy', stepLabel(reader))) : cause;
  });
  const choice = !keep && edit.kept ? await ask(edit.kept) : 'leave';
  if (choice === 'cancel') return;
  if (edit.files?.length || edit.created?.length) {
    const stored = editor.storeEdit(name, { files: edit.files ?? [], created: edit.created ?? [] }, { reviewedRevision: revision });
    await editor.flush();
    const settled = await stored;
    if (settled.status === 'refused') throw settled.error;
  }
  const steps = [step, ...edit.reached ?? []];
  if (keep) await keepHeldResults(project, { steps, element: element ?? null });
  if (choice === 'remove' && edit.kept) {
    await removeKeptResults(project, { command: 'stopKeepingResult', steps, element: element ?? null, plan: edit.kept.plan });
    released();
  }
}

/** Remove Kept Result: releases from the Store the kept outputs of `element`, or of the step's nodes marked not kept. */
export async function removeKept(editor: ProjectEditController, { step, element, released }: {
  step: string;
  element?: string;
  released(): void;
}) {
  await editor.flush();
  await removeKeptResults(editor.getSnapshot().saved.project_id, {
    command: 'removeKeptResult', steps: [step], element: element ?? null,
  });
  released();
}

/** Whether the shown plan has a kept result of `step`'s nodes marked not kept, `element`'s alone when given. */
export function keepsMarkedResults(elements: readonly (Omit<StudioPlanElement, 'requests'> & {
  requests: readonly { result?: Pick<StudioSavedLightResult, 'not_kept'> | null }[];
})[] | undefined, step: string, element?: string) {
  return (elements ?? []).some((item) => item.kind === 'analyze' && item.key.step === step && item.keep === false &&
    (element === undefined || item.name === element) &&
    item.requests.some((request) => !!request.result && !request.result.not_kept));
}

/** Remove Kept Result on an Analyze node (`element`) or step marked not kept that has kept results. */
export function removeKeptCommand({ applies, subject, instance, perform }: {
  applies: boolean;
  subject: string;
  instance: string;
  perform(): void;
}): StudioCommand {
  return bindStudioCommand('removeKeptResult', perform, { subject, instance, enabled: applies });
}

/**
 * The question Stop Keeping Result asks when the nodes it marks have kept results: their count and size, Remove Kept
 * Results or Leave. Escape cancels the command. The window draws `dialog` and passes `ask` to its commands.
 */
export function useKeptResultsDialog() {
  const [asking, setAsking] = useState<{ kept: StudioKeptResults; answer(choice: KeptResultsChoice): void }>();
  const ask = useCallback<AskKeptResults>((kept) => new Promise((resolve) => setAsking({
    kept, answer: (choice) => { setAsking(undefined); resolve(choice); },
  })), []);
  const title = asking && studioFormat(asking.kept.count === 1 ? 'keptResult' : 'keptResults', {
    count: asking.kept.count, size: studioBytes(asking.kept.size_bytes),
  });
  const dialog: ReactNode = asking && <Dialog ariaLabel={title} manageFocus closeOnBackdrop={false}
    onClose={() => asking.answer('cancel')} panelClassName="grid w-80 gap-3">
    <h2 className="font-medium">{title}</h2>
    <div className="flex justify-end gap-2">
      <Button onClick={() => asking.answer('leave')}><StudioName id="leaveKeptResults" /></Button>
      <Button variant="primary" data-dialog-autofocus onClick={() => asking.answer('remove')}><StudioName id="removeKeptResults" /></Button>
    </div>
  </Dialog>;
  return { ask, dialog };
}

/** Recompute Result: the released outputs `requests` of run `key` are made again and held for this window. */
export async function recompute(editor: ProjectEditController, key: StudioSavedTrainKey, requests: readonly string[]) {
  const revision = await editor.flush();
  const answer = await recomputeResults(editor.getSnapshot().saved.project_id, {
    revision, token: crypto.randomUUID(), key, request_ids: [...requests],
  });
  return answer.submissions ?? [] as StudioJobSubmission[];
}

/** Whether a read was refused because an output it reads is not kept and not held. */
export function notKept(error: unknown) {
  return error instanceof ApiRequestError && error.refusals.some(({ code }) => code === 'output_not_kept');
}

/** Renews, each minute while mounted, the hold on the outputs `requests` whose values the window shows. */
export function useResultHold(project: string, requests: readonly string[]) {
  const held = [...requests].sort();
  useQuery({
    queryKey: ['result-hold', project, held],
    queryFn: async ({ signal }) => { await holdResults(project, held, signal); return held; },
    enabled: held.length > 0, refetchInterval: holdRenewal, refetchIntervalInBackground: true, gcTime: 0,
  });
}

/**
 * The Keep setting, which draws `command`, beside the output's size; `size` is absent while nothing is made. `field`
 * is the target a request for the keyboard names it by.
 */
export function KeepRow({ command, keeps, size, field }: { command: StudioCommand; keeps: boolean; size?: string; field?: string }) {
  return <FieldRow label={studioName('keep')} help="keep">
    <span data-field={field} className="flex items-center gap-2">
      <span className="flex" {...commandTip(command)}>
        <Checkbox aria-label={studioName('keep')} checked={keeps} disabled={!command.enabled} onCheckedChange={() => command.run()} />
      </span>
      {size !== undefined && <span data-result-size className="tabular-nums text-shell-muted">{size}</span>}
    </span>
  </FieldRow>;
}
