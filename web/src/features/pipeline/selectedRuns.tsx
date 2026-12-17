import { createContext, useContext, useLayoutEffect, useMemo, useState, type ReactNode } from 'react';
import { useStore } from 'zustand';
import { createStore, type StoreApi } from 'zustand/vanilla';
import type { PlanRunView, PlanStepView } from './planView';
import { selectedRuns, type PipelineSelection } from './selection';

const WindowSelectionContext = createContext<StoreApi<PipelineSelection | null> | null>(null);

/** Gives the components inside it the window's selection, which they read with `useSelectedRuns`. */
export function WindowSelection({ selection, children }: { selection: PipelineSelection | null; children: ReactNode }) {
  const [store] = useState(() => createStore<PipelineSelection | null>(() => selection));
  useLayoutEffect(() => store.setState(selection, true), [store, selection]);
  return <WindowSelectionContext.Provider value={store}>{children}</WindowSelectionContext.Provider>;
}

/** The runs of `step` the window's selection holds. A reader renders again only when they change. */
export function useSelectedRuns(step: PlanStepView): readonly PlanRunView[] {
  const store = useContext(WindowSelectionContext);
  if (!store) throw new Error('useSelectedRuns reads the selection of a window, and none is around it.');
  const ids = useStore(store, (selection) => JSON.stringify(selectedRuns(step, selection).map(({ id }) => id)));
  return useMemo(() => {
    const chosen = new Set(JSON.parse(ids) as string[]);
    return step.runs.filter(({ id }) => chosen.has(id));
  }, [step, ids]);
}
