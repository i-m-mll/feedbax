import { useState, type Dispatch, type SetStateAction } from 'react';
import type { JsonValue, Project, SetDocument } from '@/generated/studioContracts';
import type { PlanStepView } from '@/features/pipeline/planView';
import type { PipelineSelection } from '@/features/pipeline/selection';
import {
  showProjectWindowView, type ProjectWindowSlot, type ProjectWindowState, type ProjectWindowView,
} from '@/features/projectWindow/projectWindowState';
import { documentPayload } from '../documentPayload';
import { projectSets, runRows, stepSetUses, type EntryPlace, type RunRows } from './setUses';

/** The Set the Set view shows, and the entry, or the member of a family entry, chosen in it. */
export interface SetShown {
  readonly set: string;
  readonly entry?: string;
  readonly member?: string;
}

/** The entry in scope: the one every Model request under the Set view's selection names. */
export interface EntryScope extends EntryPlace {
  readonly set: string;
}

/** The entries of the Set document `set`, as the project composes it. */
export function setEntries(project: Project, composed: Readonly<Record<string, JsonValue>> | undefined, set: string) {
  return (documentPayload(project.documents, composed, set) as SetDocument | undefined)?.entries ?? {};
}

/** The Set the view shows on `step`: the one chosen while it exists, else the first the step uses, else the first. */
export function shownSet(project: Project, step: string | undefined, chosen: SetShown | undefined): SetShown | undefined {
  if (chosen && project.documents?.[chosen.set]) return chosen;
  const { used, others } = projectSets(project, step);
  const first = used[0] ?? others[0];
  return first === undefined ? undefined : { set: first };
}

/**
 * The selection's rows in the table of the shown Set, and the entry in scope. Where the step uses the Set across runs
 * the run selection is the selection: runs of one entry put it in scope and runs of several mark their rows. Otherwise
 * the entry chosen in the view is.
 */
export function setSelection({ project, composed, step, selection, shown }: {
  project: Project; composed: Readonly<Record<string, JsonValue>> | undefined; step: PlanStepView | undefined;
  selection: PipelineSelection | null; shown: SetShown | undefined;
}): RunRows & { readonly axis?: string; readonly scope?: EntryScope } {
  if (!shown) return { entries: new Set() };
  const across = step && stepSetUses(project, step.id).find(({ set, use }) => set === shown.set && use === 'across_runs');
  if (step && across) {
    const rows = runRows(step, selection, across.axis, setEntries(project, composed, shown.set));
    return { ...rows, axis: across.axis, scope: rows.scope && { set: shown.set, ...rows.scope } };
  }
  const entry = shown.entry;
  return entry === undefined ? { entries: new Set() }
    : { entries: new Set([entry]), scope: { set: shown.set, entry, ...shown.member !== undefined && { member: shown.member } } };
}

/**
 * The Set the window's Set view shows, chosen in its drawer or opened from another view. `open` shows the Set view in
 * `slot` and keeps the view it replaced, to which `back` returns while the slot still shows the Set view.
 */
export function useSetShown(windowState: ProjectWindowState, setWindowState: Dispatch<SetStateAction<ProjectWindowState>>) {
  const [shown, setShown] = useState<SetShown>();
  const [left, setLeft] = useState<{ readonly slot: ProjectWindowSlot; readonly view: ProjectWindowView }>();
  const slotView = (slot: ProjectWindowSlot) => slot === 'primary' ? windowState.primaryView : windowState.secondaryView;
  const pending = left && slotView(left.slot) === 'set' ? left : undefined;
  return {
    shown,
    /** Shows `next` in the view without changing which views are shown. */
    choose: (next: SetShown) => setShown(next),
    open: (next: SetShown, slot: ProjectWindowSlot) => {
      setShown(next);
      const view = slotView(slot);
      if (view && view !== 'set') setLeft({ slot, view });
      setWindowState((current) => showProjectWindowView(current, 'set', slot));
    },
    back: pending && (() => {
      setLeft(undefined);
      setWindowState((current) => showProjectWindowView(current, pending.view, pending.slot));
    }),
  };
}

export type SetShownState = ReturnType<typeof useSetShown>;
