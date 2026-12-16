import { useSyncExternalStore } from 'react';
import { appHelp, installTooltips } from '@window-shell/browser/tooltip';
import { readSettings, subscribeSettings, writeSetting } from '@/appearance/appSettings';
import vocabulary from '@/components/activity/vocabulary.json';
import type { StudioNameId } from '@/components/activity/studioVocabulary';
import { parseContract, type StudioHelp } from '@/generated/studioContracts';
import { asApiRequestError, requestJson, sentBody } from '@/api/request';

declare const declared: unique symbol;
/** The help id of a declaration, or of one of its ports or parameters, as the Service's catalogues key it. */
export type DeclarationHelpId = string & { readonly [declared]: true };
/** The id of a thing's help: an Interface name id, or a declaration's. */
export type HelpId = StudioNameId | DeclarationHelpId;

/** The help id of declaration `key`, or of its port or parameter `name` (a nested parameter's dotted path). */
export function declarationHelpId(key: string, part?: { section: 'inputs' | 'outputs' | 'params'; name: string }) {
  return (part ? `${key}/${part.section}/${part.name}` : key) as DeclarationHelpId;
}

const interfaceHelp: Readonly<Record<string, string>> = vocabulary.help;
let service: StudioHelp = { catalogue: {} };
const listeners = new Set<() => void>();

function notify() {
  for (const listener of listeners) listener();
}

/** Reads the loaded packages' help from the Service. */
export async function loadStudioHelp(signal: AbortSignal) {
  const path = '/api/help';
  try {
    service = parseContract('StudioHelp', await requestJson(path, { signal }));
  } catch (error) {
    throw asApiRequestError(error, path);
  }
  notify();
}

/** A thing's help text, edits not yet applied included; nothing when it has none. */
export function studioHelpText(id: string): string | undefined {
  const pending = service.pending ?? {};
  if (id in pending) return pending[id] ?? undefined;
  return service.catalogue[id] ?? interfaceHelp[id];
}

export function helpShown(view: Window = window) {
  return readSettings(view).help !== false;
}

export function setHelpShown(shown: boolean, view: Window = window) {
  void writeSetting(view, 'help', shown);
}

export function useHelpShown() {
  return useSyncExternalStore((change) => subscribeSettings(window, change), () => helpShown());
}

/** The attributes that give an element the help of `id` in its tip. */
export function helpAttributes(id: HelpId | undefined) {
  return appHelp(id);
}

/** The shell's tooltips, with the help line while the Help setting is on. */
export function installStudioTooltips() {
  const remove = installTooltips(document, { help: (id) => helpShown() ? studioHelpText(id) : undefined });
  const reading = new AbortController();
  void loadStudioHelp(reading.signal).catch((error: unknown) => {
    if (!reading.signal.aborted) console.error('Studio help could not be read', error);
  });
  return () => {
    reading.abort();
    remove();
  };
}

export function subscribeStudioHelp(listener: () => void) {
  listeners.add(listener);
  return () => { listeners.delete(listener); };
}

export function useStudioHelp() {
  return useSyncExternalStore(subscribeStudioHelp, () => service);
}

/** Saves `text` as the help of `id` in the Service's pending edits; blank text removes it. */
export async function saveStudioHelp(id: HelpId, text: string) {
  const path = '/api/help/pending';
  try {
    service = parseContract('StudioHelp', await requestJson(path, {
      method: 'PUT', writes: true, body: sentBody('StudioHelpEdit', { id, text }, path, 'PUT'),
    }));
  } catch (error) {
    throw asApiRequestError(error, path);
  }
  notify();
}

let editing = false;

/** Whether clicking a thing opens its help for editing; only a Service started for editing help offers it. */
export function helpEditing() {
  return editing && service.editable === true;
}

export function setHelpEditing(next: boolean) {
  editing = next;
  notify();
}

export function useHelpEditing() {
  return useSyncExternalStore(subscribeStudioHelp, helpEditing);
}
