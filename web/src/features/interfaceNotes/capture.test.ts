// @vitest-environment jsdom

import { afterEach, expect, it, vi } from 'vitest';
import { declareCapture, shellCapture } from './capture';

afterEach(() => {
  delete window.__WINDOW_SHELL_NOTES_HOST__;
  vi.unstubAllGlobals();
});

// Catches: a picture control in a browser, where no shell can take one.
it('offers and declares no capture without the desktop shell', () => {
  expect(shellCapture()).toBeUndefined();
  declareCapture();
  expect(window.__WINDOW_SHELL_NOTES_HOST__).toBeUndefined();
});

// Catches: a DOMRect handed to the shell whole, whose extra fields the shell refuses, or bytes not offered as a PNG.
it('asks the shell for the region alone and answers a PNG', async () => {
  const png = new Uint8Array([0x89, 0x50, 0x4e, 0x47]);
  const capture = vi.fn(async (_rect: object) => png.buffer);
  vi.stubGlobal('__FEEDBAX_STUDIO_MENU__', { publish: vi.fn(), capture });
  declareCapture();
  const picture = await window.__WINDOW_SHELL_NOTES_HOST__!.capture(new DOMRect(10, 20, 300, 200));
  expect(capture).toHaveBeenCalledWith({ x: 10, y: 20, width: 300, height: 200 });
  expect(picture.type).toBe('image/png');
  expect(new Uint8Array(await picture.arrayBuffer())).toEqual(png);
});
