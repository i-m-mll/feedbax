// @vitest-environment jsdom

import { afterEach, expect, it, vi } from 'vitest';
import { shellCapture } from './studioNativeMenu';

afterEach(() => vi.unstubAllGlobals());

// Catches: a picture control in a browser, where no shell can take one.
it('offers no capture without the desktop shell', () => {
  expect(shellCapture()).toBeUndefined();
});

// Catches: a DOMRect handed to the shell whole, or bytes not offered as a PNG.
it('asks the shell for the region alone and answers a PNG', async () => {
  const png = new Uint8Array([0x89, 0x50, 0x4e, 0x47]);
  const capture = vi.fn(async (_rect: object) => png.buffer);
  vi.stubGlobal('__FEEDBAX_STUDIO_MENU__', { publish: vi.fn(), capture });
  const taken = await shellCapture()!(new DOMRect(10, 20, 300, 200));
  expect(capture).toHaveBeenCalledWith({ x: 10, y: 20, width: 300, height: 200 });
  if (!taken.ok) throw new Error('expected a picture');
  expect(taken.picture.type).toBe('image/png');
  expect(new Uint8Array(await taken.picture.arrayBuffer())).toEqual(png);
});

// Catches: a region the shell gives no picture of surfacing as a failure the note cannot state.
it('answers the shell\'s refusal as a value', async () => {
  const capture = vi.fn(async () => { throw { code: 'region_not_visible' }; });
  vi.stubGlobal('__FEEDBAX_STUDIO_MENU__', { publish: vi.fn(), capture });
  expect(await shellCapture()!(new DOMRect(-500, 0, 10, 10))).toEqual({ ok: false, refused: { code: 'region_not_visible' } });
});
