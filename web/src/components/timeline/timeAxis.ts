import { useLayoutEffect, useState, type RefObject } from 'react';
import { useStore } from 'zustand';
import { createStore, type StoreApi } from 'zustand/vanilla';

/** A horizontal extent on screen, in viewport pixels. */
export interface AxisSpan {
  readonly left: number;
  readonly width: number;
}

/**
 * The scrubber's track, which the shelf's time axis spans, so that a time is at one x in both; and where the shelf's
 * row names end, in viewport pixels, which the track starts no earlier than.
 */
interface TimeAxis {
  readonly span?: AxisSpan;
  readonly namesEnd?: number;
}

export type TimeAxisStore = StoreApi<TimeAxis>;

export function useTimeAxisStore(): TimeAxisStore {
  const [store] = useState(() => createStore<TimeAxis>(() => ({})));
  return store;
}

/** A shelf drawn without a scrubber, which lays out its own axis. */
const unmeasured: TimeAxisStore = createStore<TimeAxis>(() => ({}));

/** Calls `measure` whenever `ref`'s element changes size or the window does. */
function useMeasured(ref: RefObject<HTMLElement | null>, measure: (element: HTMLElement) => void) {
  useLayoutEffect(() => {
    const element = ref.current;
    if (!element) return;
    const update = () => measure(element);
    update();
    const observer = new ResizeObserver(update);
    observer.observe(element);
    window.addEventListener('resize', update);
    return () => {
      observer.disconnect();
      window.removeEventListener('resize', update);
    };
  });
}

/**
 * Publishes the right edge of `ref`'s element, the shelf's row names at their own width: the scrubber's track starts
 * no earlier. It stays when the shelf closes, so the scrubber does not move.
 */
export function usePublishedNamesEnd(store: TimeAxisStore | undefined, ref: RefObject<HTMLElement | null>) {
  useMeasured(ref, (element) => {
    const namesEnd = element.getBoundingClientRect().right;
    if (store && store.getState().namesEnd !== namesEnd) store.setState({ namesEnd });
  });
}

/** How far past `ref`'s element's left edge, the scrubber's line, the shelf's names end. */
export function useNamesEndWithin(store: TimeAxisStore, ref: RefObject<HTMLElement | null>): number | undefined {
  const namesEnd = useStore(store, (state) => state.namesEnd);
  const [origin, setOrigin] = useState<number>();
  useMeasured(ref, (element) => {
    const left = element.getBoundingClientRect().left;
    if (left !== origin) setOrigin(left);
  });
  return namesEnd !== undefined && origin !== undefined ? Math.ceil(namesEnd - origin) : undefined;
}

/** Publishes the extent of `ref`'s element, the scrubber's track, to `store`. */
export function usePublishedAxis(store: TimeAxisStore, ref: RefObject<HTMLElement | null>) {
  useMeasured(ref, (element) => {
    const { left, width } = element.getBoundingClientRect();
    const span = store.getState().span;
    if (span?.left !== left || span.width !== width) store.setState({ span: { left, width } });
  });
}

/** The scrubber's track as an extent of `ref`'s element, the shelf: its offset from the element's left edge and its width. */
export function useAxisWithin(store: TimeAxisStore | undefined, ref: RefObject<HTMLElement | null>): AxisSpan | undefined {
  const span = useStore(store ?? unmeasured, (state) => state.span);
  const [origin, setOrigin] = useState<number>();
  useMeasured(ref, (element) => {
    const left = element.getBoundingClientRect().left;
    if (left !== origin) setOrigin(left);
  });
  return store && span && origin !== undefined ? { left: span.left - origin, width: span.width } : undefined;
}
