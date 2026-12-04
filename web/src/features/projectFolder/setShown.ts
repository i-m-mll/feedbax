import { useState, type Dispatch, type SetStateAction } from 'react';
import {
  showProjectWindowView, type ProjectWindowSlot, type ProjectWindowState, type ProjectWindowView,
} from '@/features/projectWindow/projectWindowState';

/** The Set the Set view shows, by document id, with the entry in scope and the member of a family to mark, by key. */
export interface SetShown {
  readonly set: string;
  readonly entry?: string;
  readonly member?: string;
}

/**
 * The Set view's Set, and the view a link to it left: the window's Back returns that slot to it while the slot still
 * shows the Set view.
 */
export function useSetShown(windowState: ProjectWindowState, setWindowState: Dispatch<SetStateAction<ProjectWindowState>>) {
  const [shown, setShown] = useState<SetShown>();
  const [left, setLeft] = useState<{ readonly slot: ProjectWindowSlot; readonly view: ProjectWindowView }>();
  const viewIn = (slot: ProjectWindowSlot) => slot === 'primary' ? windowState.primaryView : windowState.secondaryView;
  return {
    shown,
    /** Shows `next` in the Set view in `slot`. */
    open(next: SetShown, slot: ProjectWindowSlot = windowState.focusedSlot) {
      const view = viewIn(slot);
      setShown(next);
      setLeft(view && view !== 'set' ? { slot, view } : undefined);
      setWindowState((current) => showProjectWindowView(current, 'set', slot));
    },
    back: left && viewIn(left.slot) === 'set' ? () => {
      setLeft(undefined);
      setWindowState((current) => showProjectWindowView(current, left.view, left.slot));
    } : undefined,
  };
}
