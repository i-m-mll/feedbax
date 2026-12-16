import { useRef, useState } from 'react';

/** `callback` as one function while the component is mounted, which calls the latest `callback`; none while there is none. */
export function useLatest<F extends (...args: never[]) => unknown>(callback: F | undefined): F | undefined {
  const latest = useRef(callback);
  latest.current = callback;
  const [stable] = useState(() => ((...args: never[]) => latest.current!(...args)) as F);
  return callback && stable;
}
