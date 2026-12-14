// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { ProjectWindow, ProjectWindowPalette } from './ProjectWindow';
import { defaultProjectWindowState } from './projectWindowState';
import { bindStudioCommand, type StudioCommand } from './studioCommands';
import { studioName } from '@/components/activity/studioVocabulary';

type Snapshot = NonNullable<Parameters<NonNullable<Window['__FEEDBAX_STUDIO_MENU__']>['publish']>[0]>;

function studio(
  run: () => void, projectName = 'First', withScene = false, rename?: () => void,
  commands: readonly StudioCommand[] = [
    bindStudioCommand('run', run), bindStudioCommand('stop', () => {}, { enabled: false }),
  ],
) {
  return <ProjectWindowPalette><ProjectWindow state={defaultProjectWindowState} onStateChange={() => {}}
    projectName={projectName} views={{ available: withScene ? ['runs', 'scene'] : ['runs'], absent: {} }}
    renderView={() => ({ body: <input aria-label="Training field" /> })}
    map={<button>Map item</button>} mapDrawer={null} compactMap={<button>Compact item</button>}
    activity={<div data-studio-activity-panel><button>Activity item</button></div>}
    commands={[
      ...commands,
      ...(rename ? [bindStudioCommand('rename', rename)] : []),
    ]} /></ProjectWindowPalette>;
}

function setup() {
  vi.stubGlobal('ResizeObserver', class { observe() {} unobserve() {} disconnect() {} });
  vi.spyOn(document, 'hasFocus').mockReturnValue(true);
}

function menu() {
  let latest: Snapshot | null = null;
  const publish = vi.fn(async (snapshot: Snapshot | null) => { latest = snapshot; });
  vi.stubGlobal('__FEEDBAX_STUDIO_MENU__', { publish });
  return {
    latest: () => latest,
    select: (id: string, scope: string) => {
      act(() => { window.dispatchEvent(new CustomEvent('studio-native-command', { detail: { scope, id } })); });
    },
  };
}

function item(snapshot: Snapshot | null, id: string) {
  return snapshot?.sections.flatMap(({ items }) => items).find((item) => item.id === id);
}

afterEach(async () => {
  cleanup();
  await Promise.resolve();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

it.each([
  { id: 'undo', key: 'z', code: 'KeyZ', accelerator: 'Cmd+Z' },
  { id: 'redo', key: 'Z', code: 'KeyZ', shiftKey: true, accelerator: 'Shift+Cmd+Z' },
  { id: 'run', key: 'r', code: 'KeyR', accelerator: 'Cmd+R' },
  { id: 'stop', key: '.', code: 'Period', accelerator: 'Cmd+.' },
] as const)('leaves $accelerator to the native menu and dispatches its command once', async ({ id, accelerator, ...key }) => {
  setup();
  const bridge = menu();
  const invoke = vi.fn();
  render(studio(vi.fn(), 'First', false, undefined, [bindStudioCommand(id, invoke)]));
  await waitFor(() => expect(item(bridge.latest(), id)).toMatchObject({ accelerator, enabled: true }));

  expect(fireEvent.keyDown(document.body, { ...key, metaKey: true })).toBe(true);
  expect(invoke).not.toHaveBeenCalled();
  bridge.select(id, bridge.latest()!.scope);
  expect(invoke).toHaveBeenCalledTimes(1);
});

it('refuses native commands from another project scope', async () => {
  setup();
  const bridge = menu();
  const first = vi.fn();
  const second = vi.fn();
  const view = render(studio(first));
  await waitFor(() => expect(item(bridge.latest(), 'run')).toMatchObject({
    id: 'run', label: 'Run', accelerator: 'Cmd+R', enabled: true,
  }));
  expect(item(bridge.latest(), 'stop')).toMatchObject({ accelerator: 'Cmd+.', enabled: false });
  expect(item(bridge.latest(), 'scene')).toMatchObject({ accelerator: 'Cmd+7', enabled: false });
  const scope = bridge.latest()!.scope;

  expect(fireEvent.keyDown(document.body, { key: 'r', code: 'KeyR', metaKey: true })).toBe(true);
  expect(first).not.toHaveBeenCalled();
  bridge.select('run', scope);
  expect(first).toHaveBeenCalledTimes(1);
  bridge.select('unknown', scope);
  expect(first).toHaveBeenCalledTimes(1);

  view.rerender(<div>{studio(second, 'Second', true)}</div>);
  await waitFor(() => expect(item(bridge.latest(), 'scene')).toMatchObject({ enabled: true }));
  bridge.select('run', scope);
  expect(second).not.toHaveBeenCalled();
  bridge.select('run', bridge.latest()!.scope);
  expect(second).toHaveBeenCalledTimes(1);
  vi.mocked(document.hasFocus).mockReturnValue(false);
  bridge.select('run', bridge.latest()!.scope);
  expect(second).toHaveBeenCalledTimes(1);
});

it('updates menu availability and rechecks the focused control on delivery', async () => {
  setup();
  const bridge = menu();
  const run = vi.fn();
  const undo = vi.fn();
  render(studio(run, 'First', false, undefined, [bindStudioCommand('run', run), bindStudioCommand('undo', undo)]));
  await waitFor(() => expect(item(bridge.latest(), 'run')?.enabled).toBe(true));
  const scope = bridge.latest()!.scope;

  act(() => { screen.getByRole('textbox', { name: 'Training field' }).focus(); });
  expect(fireEvent.keyDown(document.activeElement!, { key: 'z', code: 'KeyZ', metaKey: true })).toBe(true);
  bridge.select('undo', scope);
  expect(undo).not.toHaveBeenCalled();
  bridge.select('run', scope);
  expect(run).toHaveBeenCalledTimes(1);
  await waitFor(() => expect(bridge.latest()?.textEditing).toBe(true));
  expect(item(bridge.latest(), 'run')?.enabled).toBe(true);
  expect(item(bridge.latest(), 'undo')?.enabled).toBe(false);

  act(() => { screen.getByRole('button', { name: 'Activity item' }).focus(); });
  await waitFor(() => expect(bridge.latest()?.textEditing).toBe(false));
  expect(item(bridge.latest(), 'run')?.enabled).toBe(false);
  expect(item(bridge.latest(), 'showMap')).toMatchObject({ accelerator: 'Ctrl+Cmd+1', enabled: true });
  bridge.select('run', bridge.latest()!.scope);
  expect(run).toHaveBeenCalledTimes(1);
});

it('keeps the web shortcut in a browser without the native host', () => {
  setup();
  const run = vi.fn();
  render(studio(run));
  expect(fireEvent.keyDown(document.body, { key: 'r', code: 'KeyR', metaKey: true })).toBe(false);
  expect(run).toHaveBeenCalledTimes(1);
});

it('dispatches Model Copy from the project Edit menu and preserves text editing', async () => {
  setup();
  const bridge = menu();
  const copy = vi.fn();
  render(studio(vi.fn(), 'First', false, undefined, [bindStudioCommand('modelCopy', copy)]));
  await waitFor(() => expect(item(bridge.latest(), 'modelCopy')).toMatchObject({
    label: 'Copy', accelerator: 'Cmd+C', enabled: true,
  }));
  const scope = bridge.latest()!.scope;
  expect(fireEvent.keyDown(document.body, { key: 'c', metaKey: true })).toBe(true);
  bridge.select('modelCopy', scope);
  expect(copy).toHaveBeenCalledTimes(1);
  act(() => { screen.getByRole('textbox', { name: 'Training field' }).focus(); });
  await waitFor(() => expect(bridge.latest()?.textEditing).toBe(true));
  bridge.select('modelCopy', scope);
  expect(copy).toHaveBeenCalledTimes(1);
});

it('routes File Rename to the focused project', async () => {
  setup();
  const bridge = menu();
  const rename = vi.fn();
  const run = vi.fn();
  const view = render(studio(run, 'First', false, rename));
  await waitFor(() => expect(bridge.latest()?.sections.find(({ title }) => title === 'File')?.items)
    .toEqual([{ id: 'rename', label: 'Rename', accelerator: undefined, enabled: true }]));
  bridge.select('rename', bridge.latest()!.scope);
  expect(rename).toHaveBeenCalledTimes(1);
  view.rerender(studio(run));
  await waitFor(() => expect(item(bridge.latest(), 'rename')?.enabled).toBe(false));
  bridge.select('rename', bridge.latest()!.scope);
  expect(rename).toHaveBeenCalledTimes(1);
});

it.each([
  { host: 'desktop', keys: { openProject: true, closeProject: true } },
  { host: 'browser', keys: { openProject: false, closeProject: false } },
] as const)('lists Open Project and Close Project in the $host palette, keyed only where the File menu owns the keys', async ({ host, keys }) => {
  setup();
  HTMLDialogElement.prototype.showModal = function showModal() { this.open = true; };
  HTMLDialogElement.prototype.close = function close() { this.open = false; };
  const windowAction = vi.fn(async () => {});
  if (host === 'desktop') vi.stubGlobal('__FEEDBAX_STUDIO_MENU__', { publish: async () => {}, windowAction });
  render(studio(vi.fn()));
  expect(fireEvent.keyDown(document.body, { key: 'o', code: 'KeyO', metaKey: true })).toBe(true);
  expect(fireEvent.keyDown(document.body, { key: 'w', code: 'KeyW', metaKey: true })).toBe(true);
  fireEvent.click(screen.getByRole('button', { name: studioName('commandPalette') }));
  const option = (id: string) => document.querySelector(`[cmdk-item][data-value="${id}"]`);
  for (const [id, keyed] of Object.entries(keys)) {
    expect(option(id)?.getAttribute('aria-disabled')).not.toBe('true');
    expect(!!option(id)?.querySelector('kbd')).toBe(keyed);
  }
  if (host === 'desktop') {
    act(() => { fireEvent.click(option('closeProject')!); });
    await waitFor(() => expect(windowAction).toHaveBeenCalledWith({ kind: 'closeProject' }));
  }
  expect(windowAction).not.toHaveBeenCalledWith({ kind: 'openProject' });
});
