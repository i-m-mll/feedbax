import { useLayoutEffect, useRef } from 'react';
import { CaptureRefusedSchema, type CaptureRefused, type CaptureRegion } from '@/generated/studioContracts';
import {
  commandInContext, commandRecords, studioCommandContext, studioMenus, type StudioCommand, type StudioCommandId,
  unboundStudioCommand,
} from './studioCommands';

const sections = studioMenus.map((title) => [title, (Object.keys(commandRecords) as StudioCommandId[])
  .filter((id) => commandRecords[id].menu === title)] as const);
const menuIds = new Set<StudioCommandId>(sections.flatMap(([, ids]) => ids));
const nativeCommandEvent = 'studio-native-command';
type Context = ReturnType<typeof studioCommandContext>;

function accelerator(command: StudioCommand) {
  const shortcut = command.shortcut;
  if (!shortcut || commandRecords[command.id].accelerator === false) return undefined;
  return [
    shortcut.control && 'Ctrl', shortcut.alt && 'Alt', shortcut.shift && 'Shift',
    shortcut.primary && 'Cmd', shortcut.key,
  ].filter(Boolean).join('+');
}

export function nativeOwnsShortcut(command: StudioCommand, event: KeyboardEvent) {
  if (!window.__FEEDBAX_STUDIO_MENU__) return false;
  if (commandRecords[command.id].fileShortcut) return true;
  return menuIds.has(command.id) && !!accelerator(command) && (!command.shortcut?.primary || event.metaKey);
}

export function studioMenuPresentation(commands: readonly StudioCommand[], context: Context, composing = false) {
  const bindings = new Map(commands.map((command) => [command.id, command]));
  return {
    textEditing: context.editable,
    sections: sections.map(([title, ids]) => ({
      title,
      items: ids.filter((id) => !commandRecords[id].whenBound || bindings.has(id)).map((id) => {
        const command = bindings.get(id) ??
          unboundStudioCommand(id);
        return {
          id: command.id,
          label: command.label,
          accelerator: accelerator(command),
          enabled: command.enabled && !composing && commandInContext(command, context),
        };
      }),
    })),
  };
}

type Snapshot = ReturnType<typeof studioMenuPresentation> & { scope: string };
export type StudioWindowAction = { kind: 'drag' | 'zoom' | 'openProject' | 'closeProject' | 'representedDocument' };
interface NativeMenuHost {
  publish(snapshot: Snapshot | null): Promise<void>;
  windowAction?(action: StudioWindowAction): Promise<void>;
  /** Saves `bytes` where the user chooses in the system save panel; answers false when the user cancels. */
  saveFile?(name: string, bytes: Uint8Array): Promise<boolean>;
  /** A PNG of a region of the viewport as drawn; rejects with a `CaptureRefused` when the region gives none. */
  capture?(rect: CaptureRegion): Promise<ArrayBuffer>;
}

declare global {
  interface Window {
    readonly __FEEDBAX_STUDIO_MENU__?: NativeMenuHost;
  }
}

/** A picture of a region, or why the region gave none. */
export type CapturedPicture =
  | { readonly ok: true; readonly picture: Blob }
  | { readonly ok: false; readonly refused: CaptureRefused };

/**
 * The notes layer's `capture` port: a PNG of a region of the viewport as drawn, plots and canvases included, without
 * the elements marked `data-window-shell-capture="exclude"`. A `DOMRect` is a region.
 */
export type Capture = (rect: CaptureRegion) => Promise<CapturedPicture>;

/** The desktop shell's picture of a region; in a browser there is no shell and so no port. */
export function shellCapture(): Capture | undefined {
  const capture = window.__FEEDBAX_STUDIO_MENU__?.capture;
  if (!capture) return undefined;
  return async ({ x, y, width, height }) => {
    try {
      return { ok: true, picture: new Blob([await capture({ x, y, width, height })], { type: 'image/png' }) };
    } catch (thrown) {
      const refused = CaptureRefusedSchema.safeParse(thrown);
      if (!refused.success) throw thrown;
      return { ok: false, refused: refused.data };
    }
  };
}

let publishing = Promise.resolve();

function publish(host: NativeMenuHost, snapshot: Snapshot | null) {
  publishing = publishing.then(() => host.publish(snapshot)).catch((error: unknown) => {
    console.error('Studio menu could not be published', error);
  });
}

export function useStudioNativeMenu(commands: readonly StudioCommand[], paletteOpen: boolean) {
  const current = useRef({ commands, paletteOpen });
  const refresh = useRef<() => void>(undefined);

  useLayoutEffect(() => {
    current.current = { commands, paletteOpen };
    refresh.current?.();
  });

  useLayoutEffect(() => {
    const host = window.__FEEDBAX_STUDIO_MENU__;
    if (!host) return;
    let scope = '';
    let lastPresentation = '';
    let composing = false;
    let mounted = true;
    const context = () => studioCommandContext(document.activeElement, current.current.paletteOpen);
    const sync = () => {
      if (!mounted) return;
      const presentation = studioMenuPresentation(current.current.commands, context(), composing);
      const serialized = JSON.stringify(presentation);
      if (serialized === lastPresentation) return;
      lastPresentation = serialized;
      scope = crypto.randomUUID();
      publish(host, { scope, ...presentation });
    };
    function dispatch(event: Event) {
      if (!(event instanceof CustomEvent) || event.detail?.scope !== scope || composing || !document.hasFocus()) return;
      const command = current.current.commands.find(({ id }) => id === event.detail.id && menuIds.has(id));
      if (command && commandInContext(command, context())) command.run();
    }
    const focusChanged = () => queueMicrotask(sync);
    const compositionStarted = () => { composing = true; sync(); };
    const compositionEnded = () => { composing = false; sync(); };
    refresh.current = sync;
    window.addEventListener(nativeCommandEvent, dispatch);
    document.addEventListener('focusin', focusChanged);
    document.addEventListener('focusout', focusChanged);
    document.addEventListener('compositionstart', compositionStarted);
    document.addEventListener('compositionend', compositionEnded);
    sync();
    return () => {
      mounted = false;
      refresh.current = undefined;
      window.removeEventListener(nativeCommandEvent, dispatch);
      document.removeEventListener('focusin', focusChanged);
      document.removeEventListener('focusout', focusChanged);
      document.removeEventListener('compositionstart', compositionStarted);
      document.removeEventListener('compositionend', compositionEnded);
      publish(host, null);
    };
  }, []);
}
