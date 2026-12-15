// Neither the node nor the jsdom test environment provides ResizeObserver; components that measure layout need one.
if (typeof globalThis.ResizeObserver === 'undefined') {
  globalThis.ResizeObserver = class {
    observe() {}
    unobserve() {}
    disconnect() {}
  };
}

// jsdom lays nothing out, so a range has no box; components that measure content need one.
if (typeof Range !== 'undefined' && !Range.prototype.getBoundingClientRect) {
  Range.prototype.getBoundingClientRect = () => new DOMRect();
}

// Node defines its own `localStorage`, undefined unless started with a storage file, and it hides jsdom's.
if (typeof window !== 'undefined' && globalThis.localStorage === undefined && 'jsdom' in window) {
  Object.defineProperty(globalThis, 'localStorage', { value: (window as unknown as { jsdom: { window: Window } }).jsdom.window.localStorage, configurable: true });
}

// No home serves a test's window, so it starts with no stored settings.
if (typeof window !== 'undefined') window.__FEEDBAX_SETTINGS__ = {};

// jsdom scrolls nothing, and does not define scrollIntoView.
if (typeof Element !== 'undefined' && !Element.prototype.scrollIntoView) {
  Element.prototype.scrollIntoView = () => {};
}

// Studio's shortcuts follow the platform; the tests press them as on macOS, where Studio is built.
if (typeof window !== 'undefined' && 'jsdom' in window) {
  Object.defineProperty(navigator, 'platform', { value: 'MacIntel', configurable: true });
}

import { configure } from '@testing-library/dom';
import { vi } from 'vitest';

// A state a test waits for may take longer than the default second on a busy machine. It stays below Vitest's own limit
// for a test, so that a state that never comes is still reported with what the page showed.
configure({ asyncUtilTimeout: 4_000 });

// Neither test environment runs workers, so the map is laid out in-process.
vi.mock('elkjs/lib/elk-api.js', async () => {
  const { default: InProcess } = await import('elkjs/lib/elk.bundled.js');
  return { default: class extends InProcess { constructor() { super(); } } };
});
