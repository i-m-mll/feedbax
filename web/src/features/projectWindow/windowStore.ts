/** Where a window keeps one thing about its project: with the native shell's service, or in this browser's storage. */
export interface WindowStore {
  read(signal?: AbortSignal): Promise<unknown>;
  write(body: string): Promise<void>;
}

const places = {
  /** Small enough for a request that outlives the window. */
  arrangement: { path: 'preferences/windows', key: 'window', keepalive: true },
  lastSeen: { path: 'last-seen', key: 'last-seen', keepalive: false },
} as const;

export function windowStore(native: boolean, kept: keyof typeof places, projectId: string): WindowStore {
  const { path, key, keepalive } = places[kept];
  if (!native) {
    const item = `feedbax.studio.${key}.${projectId}`;
    return {
      read: async () => JSON.parse(localStorage.getItem(item) ?? 'null'),
      write: async (body) => localStorage.setItem(item, body),
    };
  }
  const endpoint = `/api/desktop/${path}/${encodeURIComponent(projectId)}`;
  return {
    read: async (signal) => {
      const response = await fetch(endpoint, { signal });
      if (!response.ok) throw new Error(`${endpoint} returned ${response.status}`);
      return response.json();
    },
    write: async (body) => {
      const response = await fetch(endpoint, {
        method: 'PUT', headers: { 'Content-Type': 'application/json' }, body, keepalive,
      });
      if (!response.ok) throw new Error(`${endpoint} returned ${response.status}`);
    },
  };
}
