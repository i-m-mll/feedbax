import { useEffect, type RefObject } from 'react';
import { installTitleBarDrag, shellHost } from '@window-shell/browser/titlebar';
import type { StudioWindowAction } from './studioNativeMenu';

export async function windowAction(action: StudioWindowAction) {
  try {
    await window.__FEEDBAX_STUDIO_MENU__?.windowAction?.(action);
  } catch (error) {
    console.error('Studio window action failed', error);
  }
}

/** Has the native host ask the Service which declaration the window represents, for its title and title-bar file. */
export function representedDocumentMoved() {
  void windowAction({ kind: 'representedDocument' });
}

/** Gives the bar the shell's drag and zoom. */
export function useStudioTitleBar(bar: RefObject<HTMLElement | null>) {
  useEffect(() => {
    if (!bar.current || shellHost() !== 'native') return;
    return installTitleBarDrag(bar.current, {
      startDrag: () => void windowAction({ kind: 'drag' }),
      toggleZoom: () => void windowAction({ kind: 'zoom' }),
    });
  }, [bar]);
}
