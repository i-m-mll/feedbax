// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest';
import { readSettings, writeSetting } from './appSettings';

afterEach(() => {
  delete window.__FEEDBAX_SETTINGS__;
  vi.unstubAllGlobals();
});

/** The home's settings file, served at one path whatever port the backend listens on. */
function settingsFile() {
  let body = 'null';
  vi.stubGlobal('fetch', vi.fn(async (_path: string, init?: RequestInit) => {
    if (init?.method === 'PUT') body = String(init.body);
    return new Response(init?.method === 'PUT' ? null : body, { status: init?.method === 'PUT' ? 204 : 200 });
  }));
  vi.stubGlobal('XMLHttpRequest', class {
    status = 0;
    responseText = '';
    open() {}
    send() { this.status = 200; this.responseText = body; }
  });
}

/** Catches a window keeping settings in browser storage, which other origins and the home's backend cannot read. */
it("keeps a setting in the home's file, where a window at another port reads it", async () => {
  settingsFile();
  await writeSetting(window, 'density', 'compact');
  expect(localStorage.length).toBe(0);
  delete window.__FEEDBAX_SETTINGS__;
  expect(readSettings(window).density).toBe('compact');
});
