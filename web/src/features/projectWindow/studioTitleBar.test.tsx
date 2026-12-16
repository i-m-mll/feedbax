// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { useRef } from 'react';
import { afterEach, expect, it, vi } from 'vitest';
import { useStudioTitleBar } from './studioTitleBar';

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  delete document.documentElement.dataset.shellHost;
});

function Bar() {
  const bar = useRef<HTMLElement>(null);
  useStudioTitleBar(bar);
  return <header ref={bar} data-shell-drag-region>
    <h1>project</h1>
    <button type="button">Open command palette</button>
  </header>;
}

it('drags the native window from the bar', () => {
  const windowAction = vi.fn(async () => {});
  vi.stubGlobal('__FEEDBAX_STUDIO_MENU__', { windowAction });
  document.documentElement.dataset.shellHost = 'native';
  render(<Bar />);

  fireEvent.mouseDown(screen.getByRole('button'), { button: 0, detail: 1 });
  fireEvent.mouseDown(screen.getByRole('heading'), { button: 0, detail: 1 });
  expect(windowAction.mock.calls).toEqual([[{ kind: 'drag' }]]);
});

it('leaves a browser title bar to the browser', () => {
  render(<Bar />);
  expect(fireEvent.mouseDown(screen.getByRole('heading'), { button: 0, detail: 1 })).toBe(true);
});
