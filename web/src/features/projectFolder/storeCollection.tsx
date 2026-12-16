import { useState, type ReactNode } from 'react';
import { applyCollection, collectionPlan, emptyTrash, restoreRemoval } from '@/api/storeCollection';
import { studioBytes, studioFormat, studioName, type StudioNameId } from '@/components/activity/studioVocabulary';
import { Button } from '@/components/ui/Button';
import { Dialog } from '@/components/ui/Dialog';
import { FieldRow } from '@/components/ui/FieldRow';
import type { StudioCollectionPlan, StudioStoreFiles } from '@/generated/studioContracts';
import { StudioName } from '@/help/StudioName';
import { bindStudioCommand } from '@/features/projectWindow/studioCommands';

const parts = [
  ['results', 'pastResults'], ['objects', 'unusedFiles'], ['leftovers', 'leftovers'], ['emptied', 'oldTrash'],
] as const satisfies readonly (readonly [keyof StudioCollectionPlan, StudioNameId])[];

const filesText = ({ count, size_bytes }: StudioStoreFiles) => studioFormat('storeFiles', { count, size: studioBytes(size_bytes) });

/**
 * Remove Past Results, Restore and Empty Trash, on the project's Store. Remove Past Results asks for the collection
 * plan only when invoked, shows what it lists, and removes it once confirmed; Restore puts back the newest removal the
 * trash holds. `perform` runs each as a window gesture; `changed` is called once the Store's results changed.
 */
export function useStoreCollection({ project, signal, perform, changed }: {
  project: string;
  signal: AbortSignal;
  perform(work: () => Promise<void>): void;
  changed(): void;
}) {
  const [asking, setAsking] = useState<{ plan: StudioCollectionPlan; answer(remove: boolean): void }>();
  const ask = (plan: StudioCollectionPlan) => new Promise<boolean>((resolve) => setAsking({
    plan, answer: (remove) => { setAsking(undefined); resolve(remove); },
  }));
  const commands = [
    bindStudioCommand('removePastResults', () => perform(async () => {
      const plan = await collectionPlan(project, signal);
      if (!await ask(plan)) return;
      await applyCollection(project, plan.plan);
      changed();
    })),
    bindStudioCommand('restoreRemoval', () => perform(async () => {
      await restoreRemoval(project);
      changed();
    })),
    bindStudioCommand('emptyTrash', () => perform(async () => { await emptyTrash(project); })),
  ];
  const title = studioName('removePastResults');
  const dialog: ReactNode = asking && <Dialog ariaLabel={title} manageFocus closeOnBackdrop={false}
    onClose={() => asking.answer(false)} panelClassName="grid w-80 gap-3">
    <h2 className="font-medium">{title}</h2>
    <div className="grid gap-1">
      {parts.map(([part, name]) => <FieldRow key={part} label={studioName(name)} help={name}>
        <span className="tabular-nums" data-store-part={part}>{filesText(asking.plan[part])}</span>
      </FieldRow>)}
    </div>
    <div className="flex justify-end gap-2">
      <Button onClick={() => asking.answer(false)}><StudioName id="cancel" /></Button>
      <Button variant="primary" data-dialog-autofocus onClick={() => asking.answer(true)}><StudioName id="removePastResults" /></Button>
    </div>
  </Dialog>;
  return { commands, dialog };
}
