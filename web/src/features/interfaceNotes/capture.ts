/** A region of the viewport, in CSS pixels; a `DOMRect` is one. */
export interface CaptureRect {
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
}

/** The notes layer's `capture` port: a PNG of a region of the window as drawn, plots and canvases included. */
export type Capture = (rect: CaptureRect) => Promise<Blob>;

declare global {
  interface Window {
    /** The ports a host page declares for an embedded notes layer, such as Mandible's. */
    __WINDOW_SHELL_NOTES_HOST__?: { readonly capture: Capture };
  }
}

/** The desktop shell's picture of a region; in a browser there is no shell and so no port. */
export function shellCapture(): Capture | undefined {
  const capture = window.__FEEDBAX_STUDIO_MENU__?.capture;
  if (!capture) return undefined;
  return async ({ x, y, width, height }) =>
    new Blob([await capture({ x, y, width, height })], { type: 'image/png' });
}

/** Declares the shell's capture for an embedded notes layer; declares nothing in a browser. */
export function declareCapture() {
  const capture = shellCapture();
  if (capture) window.__WINDOW_SHELL_NOTES_HOST__ = Object.freeze({ capture });
}
