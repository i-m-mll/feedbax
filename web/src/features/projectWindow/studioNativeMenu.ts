import { useLayoutEffect, useRef } from 'react';
import { projectWindowViews } from './projectWindowState';
import {
  commandInContext, nativeFileShortcuts, studioCommandContext, type StudioCommand, type StudioCommandId,
  unboundStudioCommand,
} from './studioCommands';

const groups = {
  App: ['settings'],
  File: ['rename'],
  Edit: [
    'undo', 'redo', 'addComponent', 'connectPorts', 'modelSelectAll', 'modelRemove',
    'modelRename', 'modelDuplicate', 'modelGroup', 'modelUngroup', 'modelCopy', 'modelCut', 'modelPaste',
    'flip', 'arrange', 'enter', 'leave', 'addDelay', 'addHold', 'addIntervention', 'addProbe', 'addWaypoint', 'removeWaypoint',
    'keepResult', 'stopKeepingResult', 'removeKeptResult',
  ],
  View: [
    'commandPalette', 'showMap', 'showBoth', 'showDetails', 'showSteps', 'showDrawer', 'showInspector',
    'splitDetails', 'switchSlot', ...projectWindowViews, 'back', 'forward', 'nextRegion', 'previousRegion',
    'clearFocus', 'collapseAll', 'lock', 'fitView', 'zoomIn', 'zoomOut', 'activity', 'problems', 'retry',
    'themeSystem', 'themeLight', 'themeDark',
  ],
  Run: ['run', 'runUntil', 'runAgain', 'runWithChanges', 'stop', 'resume', 'resumeUntil', 'forceStop', 'openRun', 'promoteSideRun', 'dismissSideRun', 'dismissAllRuns', 'recomputeResult'],
  Plan: ['newStep', 'newSweep', 'useSet', 'pivot'],
} as const satisfies Record<string, readonly StudioCommandId[]>;
const sections = Object.entries(groups) as [keyof typeof groups, readonly StudioCommandId[]][];
const menuIds = new Set<StudioCommandId>(sections.flatMap(([, ids]) => ids));
const documentClipboard = new Set<StudioCommandId>(['modelSelectAll', 'modelCut', 'modelCopy', 'modelPaste']);
const nativeCommandEvent = 'studio-native-command';
type Context = ReturnType<typeof studioCommandContext>;

function accelerator(command: StudioCommand) {
  const shortcut = command.shortcut;
  // Escape also cancels controls and dialogs inside the webview.
  if (!shortcut || command.id === 'clearFocus' || command.id === 'addComponent') return undefined;
  return [
    shortcut.control && 'Ctrl', shortcut.alt && 'Alt', shortcut.shift && 'Shift',
    shortcut.primary && 'Cmd', shortcut.key,
  ].filter(Boolean).join('+');
}

export function nativeOwnsShortcut(command: StudioCommand, event: KeyboardEvent) {
  if (!window.__FEEDBAX_STUDIO_MENU__) return false;
  if (command.id in nativeFileShortcuts) return true;
  return menuIds.has(command.id) && !!accelerator(command) && (!command.shortcut?.primary || event.metaKey);
}

export function studioMenuPresentation(commands: readonly StudioCommand[], context: Context, composing = false) {
  const bindings = new Map(commands.map((command) => [command.id, command]));
  return {
    textEditing: context.editable,
    sections: sections.map(([title, ids]) => ({
      title,
      items: ids.filter((id) => !documentClipboard.has(id) || bindings.has(id)).map((id) => {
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
}

declare global {
  interface Window {
    readonly __FEEDBAX_STUDIO_MENU__?: NativeMenuHost;
  }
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
