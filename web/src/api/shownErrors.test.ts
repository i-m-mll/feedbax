// @vitest-environment jsdom

import { afterEach, expect, it, vi } from 'vitest';
import { patchProjectFolder } from '@/api/projectFolders';
import { ApiRequestError, requestJson } from '@/api/request';
import { parseContract } from '@/generated/studioContracts';
import { shownError, watchShownErrors } from './shownErrors';

afterEach(() => vi.unstubAllGlobals());

// Catches an error shown with no way back to its cause: no ref on its element, or no record of it in the log.
it('shows a refused write as Studio\'s defect, under a ref its element carries and the service log records', async () => {
  const fetch = vi.fn(async (_path: string, _init?: RequestInit) => new Response(null, { status: 204 }));
  vi.stubGlobal('fetch', fetch);
  vi.spyOn(console, 'error').mockImplementation(() => {});
  const stop = watchShownErrors(document.body);
  const revision = 'a'.repeat(64);
  const edit = { revision, address: { kind: 'step' as const, id: 'evaluate' }, patches: [{ op: 'add' as const, path: '/inputs/subject', value: { step: 'train', where: undefined } }] };

  const error = await patchProjectFolder('reaches', edit as never).catch((failure: unknown) => failure);
  const text = shownError(error);
  const alert = document.createElement('p');
  alert.setAttribute('role', 'alert');
  document.body.append(alert);
  alert.textContent = text;
  await Promise.resolve();
  stop();

  const ref = alert.getAttribute('data-note-ref');
  expect(ref).toMatch(/^[0-9a-f]{8}$/);
  expect(text).toContain(ref);
  const logged = fetch.mock.calls.filter(([path]) => path === '/api/studio/errors');
  expect(logged.map(([, init]) => parseContract('StudioErrorReport', JSON.parse(String(init?.body))))).toEqual([
    expect.objectContaining({
      ref, kind: 'request', path: '/api/projects/reaches', method: 'PATCH', contract: 'StudioProjectPatch',
      issues: expect.arrayContaining([expect.stringContaining('patches.0.value.where')]), sent: expect.objectContaining({ revision }),
    }),
  ]);
  expect(fetch.mock.calls.some(([path]) => path === '/api/projects/reaches')).toBe(false);
  expect(shownError(error)).toBe(text);
  expect(fetch.mock.calls.filter(([path]) => path === '/api/studio/errors')).toHaveLength(1);
});

// Catches a refusal shown as the status line or a raw body instead of its declared text, a record a caller cannot
// branch on by code, and a service defect shown under a ref the service's log does not have.
it('reads a refusal as its record and text, and a service defect under the service\'s ref', async () => {
  const answers = [
    Response.json({ refusals: [{ code: 'value_above_maximum', at: { pointer: '/n' }, maximum: 3 }] }, { status: 422 }),
    Response.json({ defect: '0badc0de' }, { status: 500 }),
    Response.json({ refusals: [{ code: 'no_such_code' }] }, { status: 422 }),
  ];
  vi.stubGlobal('fetch', vi.fn(async (path: string) => path === '/api/studio/errors' ? new Response(null, { status: 204 }) : answers.shift()!));
  vi.spyOn(console, 'error').mockImplementation(() => {});

  const refused = await requestJson('/api/thing', { signal: new AbortController().signal }).catch((failure: unknown) => failure);
  expect(refused).toBeInstanceOf(ApiRequestError);
  expect((refused as ApiRequestError).refusals).toEqual([{ code: 'value_above_maximum', at: { pointer: '/n' }, maximum: 3 }]);
  expect(shownError(refused)).toBe('Must be at most 3.');

  const defect = await requestJson('/api/thing', { signal: new AbortController().signal }).catch((failure: unknown) => failure);
  expect((defect as ApiRequestError).refusals).toEqual([]);
  expect(shownError(defect)).toContain('0badc0de');

  const unreadable = await requestJson('/api/thing', { signal: new AbortController().signal }).catch((failure: unknown) => failure);
  expect((unreadable as ApiRequestError).kind).toBe('response');
});
