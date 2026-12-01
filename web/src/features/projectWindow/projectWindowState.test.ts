// @vitest-environment jsdom
import { act, renderHook, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ContractViolation } from '@/generated/studioContracts';
import { fitProjectWindow } from './projectWindowLayout';
import {
  defaultProjectWindowState, projectWindowSlotView, sectionOpen, showProjectWindowView, useProjectWindowState,
  withSectionOpen,
} from './projectWindowState';

afterEach(() => {
  localStorage.clear();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  delete document.documentElement.dataset.shellHost;
});

describe('Studio window arrangement', () => {
  it('folds a slot under space pressure while preserving its preferred width and the drawer', () => {
    const state = showProjectWindowView({ ...defaultProjectWindowState, secondaryWidth: 390 }, 'scene', 'secondary');
    const wide = fitProjectWindow(1230, 700, state);
    const narrow = fitProjectWindow(850, 700, state);
    expect(wide.secondary.open).toBe(true);
    expect(narrow.secondary.open).toBe(false);
    expect(narrow.secondary.size).toBeGreaterThan(0);
    expect(narrow.detailsDrawer.size).toBe(wide.detailsDrawer.size);
    expect(fitProjectWindow(1230, 700, state).secondary.size).toBe(390);
    expect(state.focusedSlot).toBe('secondary');
  });

  it('retains view preferences when the selection temporarily has different views', () => {
    const state = showProjectWindowView({ ...defaultProjectWindowState, mode: 'map' }, 'scene', 'secondary');
    expect(state.mode).toBe('both');
    expect(projectWindowSlotView(state, 'secondary', ['runs', 'analysis'])).toBe('runs');
    expect(projectWindowSlotView(state, 'secondary', ['runs', 'scene'])).toBe('scene');
  });

  it('restores independent native preferences without persisting focus', async () => {
    const preferences = new Map<string, unknown>();
    document.documentElement.dataset.shellHost = 'native';
    const fetch = vi.fn(async (path: string, init?: RequestInit) => {
      if (init?.method === 'PUT') {
        preferences.set(path, JSON.parse(String(init.body)));
        return new Response(null, { status: 204 });
      }
      return Response.json(preferences.get(path) ?? null);
    });
    vi.stubGlobal('fetch', fetch);
    const first = renderHook(() => useProjectWindowState('one'));
    act(() => first.result.current[1]((state) => ({
      ...withSectionOpen(showProjectWindowView(state, 'scene', 'secondary'), 'model.library', false),
      mode: 'details',
      mapHeight: 305,
      mapDrawerOpen: false,
      detailsDrawerWidth: 193,
    })));
    await waitFor(() => expect(preferences.size).toBe(1));
    first.unmount();

    const reopened = renderHook(({ id }) => useProjectWindowState(id), { initialProps: { id: 'one' } });
    await waitFor(() => expect(reopened.result.current[0]).toMatchObject({
      mode: 'details',
      secondaryView: 'scene',
      focusedSlot: 'primary',
      mapHeight: 305,
      mapDrawerOpen: false,
      detailsDrawerWidth: 193,
    }));
    expect(sectionOpen(reopened.result.current[0], 'model.library')).toBe(false);
    expect(sectionOpen(reopened.result.current[0], 'model.outline')).toBe(true);
    expect(preferences.values().next().value).not.toHaveProperty('focusedSlot');
    await act(async () => reopened.rerender({ id: 'two' }));
    expect(reopened.result.current[0]).toEqual(defaultProjectWindowState);
  });

  it('refuses to save a field outside the arrangement, which the desktop endpoint would refuse', () => {
    const fetch = vi.fn();
    vi.stubGlobal('fetch', fetch);
    vi.spyOn(console, 'error').mockImplementation(() => {});
    const window = renderHook(() => useProjectWindowState('one'));
    expect(() => act(() => window.result.current[1]((state) => ({ ...state, extraProjectData: 'outside' }))))
      .toThrow(ContractViolation);
    expect(localStorage.length).toBe(0);
  });

  it('restores a browser arrangement per project from local storage', async () => {
    localStorage.clear();
    const fetch = vi.fn();
    vi.stubGlobal('fetch', fetch);
    const first = renderHook(() => useProjectWindowState('one'));
    act(() => first.result.current[1]((state) => ({ ...showProjectWindowView(state, 'model', 'primary'), mapHeight: 400 })));
    await waitFor(() => expect(localStorage.length).toBe(1));
    first.unmount();
    const reopened = renderHook(({ id }) => useProjectWindowState(id), { initialProps: { id: 'one' } });
    await waitFor(() => expect(reopened.result.current[0]).toMatchObject({ primaryView: 'model', mapHeight: 400 }));
    await act(async () => reopened.rerender({ id: 'two' }));
    expect(reopened.result.current[0]).toEqual(defaultProjectWindowState);
    expect(fetch).not.toHaveBeenCalled();
  });

  it('acknowledges the latest arrangement when close follows an in-flight write', async () => {
    document.documentElement.dataset.shellHost = 'native';
    let finishFirst: () => void = () => {};
    const first = new Promise<Response>((resolve) => {
      finishFirst = () => resolve(new Response(null, { status: 204 }));
    });
    const writes: number[] = [];
    vi.stubGlobal('fetch', vi.fn(async (_path: string, init?: RequestInit) => {
      if (init?.method !== 'PUT') return Response.json(null);
      writes.push(JSON.parse(String(init.body)).mapHeight);
      return writes.length === 1 ? first : new Response(null, { status: 204 });
    }));
    const windowState = renderHook(() => useProjectWindowState('one'));
    act(() => windowState.result.current[1]((state) => ({ ...state, mapHeight: 400 })));
    await waitFor(() => expect(writes).toEqual([400]));
    act(() => windowState.result.current[1]((state) => ({ ...state, mapHeight: 500 })));
    await act(async () => {
      const flush = window.__FEEDBAX_FLUSH_WINDOW_PREFERENCES__!();
      finishFirst();
      await flush;
    });
    expect(writes).toEqual([400, 500]);
    act(() => windowState.result.current[1]((state) => ({ ...state, mapHeight: 600 })));
    expect(windowState.result.current[0].mapHeight).toBe(500);
  });

  it('retries a failed preference save when the native session reconnects', async () => {
    document.documentElement.dataset.shellHost = 'native';
    const report = vi.spyOn(console, 'error').mockImplementation(() => {});
    const writes: number[] = [];
    vi.stubGlobal('fetch', vi.fn(async (_path: string, init?: RequestInit) => {
      if (init?.method !== 'PUT') return Response.json(null);
      writes.push(JSON.parse(String(init.body)).mapHeight);
      return new Response(null, { status: writes.length === 1 ? 503 : 204 });
    }));
    const windowState = renderHook(() => useProjectWindowState('one'));
    act(() => windowState.result.current[1]((state) => ({ ...state, mapHeight: 460 })));
    await waitFor(() => expect(report).toHaveBeenCalledOnce());
    await act(async () => { window.dispatchEvent(new Event('studio-native-reconnected')); });
    expect(writes).toEqual([460, 460]);
    report.mockRestore();
  });
});
