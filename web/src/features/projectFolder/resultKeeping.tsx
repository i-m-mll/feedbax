import { useQuery } from '@tanstack/react-query';
import { holdResults, keepHeldResults, ReadByStep, recomputeResults, resultKeepEdit } from '@/api/resultKeeping';
import { studioBytes, studioName, studioReason } from '@/components/activity/studioVocabulary';
import { Checkbox } from '@/components/ui/Checkbox';
import { FieldRow } from '@/components/ui/FieldRow';
import type { Step, StudioJobSubmission, StudioSavedLightResult, StudioSavedTrainKey } from '@/generated/studioContracts';
import { bindStudioCommand, commandTip, type StudioCommand } from '@/features/projectWindow/studioCommands';
import type { ProjectEditController } from './projectEditController';

/** How often a window showing an output the Store does not keep renews its hold on it. */
const holdRenewal = 60_000;

/** Whether step `id` keeps the outputs of its operations that set nothing: its own setting, else its base chain's. */
export function stepKeeps(steps: Readonly<Record<string, Step>> | undefined, id: string) {
  const seen = new Set<string>();
  for (let at: string | undefined = id; at !== undefined && !seen.has(at);) {
    seen.add(at);
    const step: Step | undefined = steps?.[at];
    if (step?.keep != null) return step.keep;
    const base: Step['base'] | undefined = step?.base;
    at = base && 'step' in base && !base.unresolved ? base.step : undefined;
  }
  return true;
}

/** What a result shows where its size goes: the bytes it recorded, or Not kept once the Host has released them. */
export function resultSize(result: Pick<StudioSavedLightResult, 'size_bytes' | 'not_kept'>) {
  return result.not_kept ? studioName('notKept') : studioBytes(result.size_bytes);
}

/**
 * Keep Result or Stop Keeping Result on an Analyze node (`element`) or on an Analyze step: whichever changes `keeps`.
 * Stop Keeping Result does not apply while a Train or Evaluate step reads the output; `readers` names those steps.
 */
export function keepCommand({ keeps, readers, applies, subject, instance, stepLabel, perform }: {
  keeps: boolean;
  readers: readonly string[];
  applies: boolean;
  subject: string;
  instance: string;
  stepLabel(step: string): string;
  perform(keep: boolean): void;
}): StudioCommand {
  return keeps
    ? bindStudioCommand('stopKeepingResult', () => perform(false), {
      subject, instance, enabled: applies, reason: readers.length ? studioReason('readBy', stepLabel(readers[0])) : undefined,
    })
    : bindStudioCommand('keepResult', () => perform(true), { subject, instance, enabled: applies });
}

/**
 * Saves whether the Store keeps `element`'s output, or with none the step's operations' that set nothing, as one Undo
 * entry; Keep Result then gives the Store the outputs the Host still holds.
 */
export async function storeKeep(editor: ProjectEditController, { step, element, keep, chosen, name, stepLabel }: {
  step: string;
  element?: string;
  keep: boolean;
  /** The steps an edit of a shared Analysis document is for. */
  chosen?: Iterable<string>;
  name: string;
  stepLabel(step: string): string;
}) {
  const { project_id: project, revision } = editor.getSnapshot().saved;
  const edit = await resultKeepEdit(project, {
    revision, step, element: element ?? null, keep, chosen_steps: [...chosen ?? []],
  }).catch((cause: unknown) => {
    throw cause instanceof ReadByStep ? new Error(studioReason('readBy', stepLabel(cause.reader))) : cause;
  });
  if (edit.files?.length || edit.created?.length) {
    const stored = editor.storeEdit(name, { files: edit.files ?? [], created: edit.created ?? [] }, { reviewedRevision: revision });
    await editor.flush();
    const settled = await stored;
    if (settled.status === 'refused') throw settled.error;
  }
  if (keep) await keepHeldResults(project, { step, element: element ?? null });
}

/** Recompute Result: the released outputs `requests` of run `key` are made again and held for this window. */
export async function recompute(editor: ProjectEditController, key: StudioSavedTrainKey, requests: readonly string[]) {
  const revision = await editor.flush();
  const answer = await recomputeResults(editor.getSnapshot().saved.project_id, {
    revision, token: crypto.randomUUID(), key, request_ids: [...requests],
  });
  return answer.submissions ?? [] as StudioJobSubmission[];
}

/** Renews, each minute while mounted, the hold on the outputs `requests` whose values the window shows. */
export function useResultHold(project: string, requests: readonly string[]) {
  const held = [...requests].sort();
  useQuery({
    queryKey: ['result-hold', project, held],
    queryFn: async () => { await holdResults(project, held); return held; },
    enabled: held.length > 0, refetchInterval: holdRenewal, refetchIntervalInBackground: true, gcTime: 0,
  });
}

/** The Keep setting, which draws `command`, beside the output's size; `size` is absent while nothing is made. */
export function KeepRow({ command, keeps, size }: { command: StudioCommand; keeps: boolean; size?: string }) {
  return <FieldRow label={studioName('keep')} help="keep">
    <span className="flex items-center gap-2">
      <span className="flex" {...commandTip(command)}>
        <Checkbox aria-label={studioName('keep')} checked={keeps} disabled={!command.enabled} onCheckedChange={() => command.run()} />
      </span>
      {size !== undefined && <span data-result-size className="tabular-nums text-shell-muted">{size}</span>}
    </span>
  </FieldRow>;
}
