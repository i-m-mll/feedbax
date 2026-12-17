import {
  commandAttributes as shellCommandAttributes, editsText, shortcutLabel, type Command, type Shortcut,
} from '@window-shell/browser/commands';
import {
  ArrowLeft, ArrowRight, ArrowRightToLine, ChevronLast, Command as CommandGlyph, Grid2x2, OctagonX, PanelLeft, PanelRight, Play, RotateCw, SlidersHorizontal, Square, SquareArrowOutUpRight, StepForward,
  type LucideIcon,
} from 'lucide-react';
import { studioAccessibleName, studioFormat, studioName, type StudioNameId } from '@/components/activity/studioVocabulary';
import { appearanceChoices, type AppearanceCommandId } from '@/appearance/appearance';
import { studioLabel } from '@/help/StudioName';
import { helpAttributes } from '@/help/studioHelp';
import { bindGesture, invokeGesture, rebindGesture, type Reads } from './heldGestures';
import { projectWindowViews, type ProjectWindowView } from './projectWindowState';

const primary = (key: string, modifiers: Omit<Shortcut, 'key' | 'primary'> = {}): Shortcut => ({
  key, primary: true, ...modifiers,
});

/** The glyphs commands are drawn with, by name. */
const glyphs = {
  ArrowLeft, ArrowRight, ArrowRightToLine, ChevronLast, CommandGlyph, Grid2x2, OctagonX, PanelLeft, PanelRight, Play,
  RotateCw, SlidersHorizontal, Square, SquareArrowOutUpRight, StepForward,
} satisfies Record<string, LucideIcon>;

/** The menus of the desktop app, in their order. */
export const studioMenus = ['App', 'File', 'Edit', 'View', 'Run', 'Plan'] as const;

/**
 * What Studio declares of a command, whatever binds it. Each command has one record; the desktop menus list the
 * commands of each in the records' order.
 */
export interface CommandRecord {
  readonly shortcut?: Shortcut;
  /** Its key in the desktop app, whose File menu owns it; in a browser the browser owns it. */
  readonly fileShortcut?: Shortcut;
  readonly glyph?: keyof typeof glyphs;
  /** It acts on the selection, which Activity has none of. */
  readonly selection?: true;
  /**
   * It changes only how the window shows the workspace, such as which view, region or Model graph it shows, and reads
   * nothing the workspace is settling: it runs at once while the workspace is unsettled, unless a gesture made before
   * it is held.
   */
  readonly view?: true;
  /** It acts on a canvas's selection, so a focused text field keeps its key. */
  readonly canvas?: true;
  readonly menu?: typeof studioMenus[number];
  /** Its menu item takes no key: Escape also cancels controls and dialogs inside the webview, and A types. */
  readonly accelerator?: false;
  /** Its menu item is listed only while something binds it, as a document's clipboard commands are. */
  readonly whenBound?: true;
  /** The action of a job it asks for, which the job allows or not. */
  readonly job?: 'checkpoint' | 'force' | 'resume';
}

const viewRecords = Object.fromEntries(projectWindowViews.map((id, index) => [id, {
  view: true, menu: 'View', ...index < 9 && { shortcut: primary(String(index + 1)) },
}])) as Record<ProjectWindowView, CommandRecord>;

const appearanceRecords = Object.fromEntries(Object.entries(appearanceChoices).flatMap(([choice, { commands }]) =>
  Object.values(commands).map((id) => [id, choice === 'theme' ? { menu: 'View' } : {}]))) as Record<AppearanceCommandId, CommandRecord>;

const records = {
  settings: { shortcut: primary(','), view: true, menu: 'App' },
  rename: { menu: 'File' },
  undo: { shortcut: primary('Z'), menu: 'Edit' },
  redo: { shortcut: primary('Z', { shift: true }), menu: 'Edit' },
  addComponent: { shortcut: { key: 'A', shift: true }, selection: true, canvas: true, menu: 'Edit', accelerator: false },
  connectPorts: { selection: true, menu: 'Edit' },
  modelSelectAll: { shortcut: primary('A'), selection: true, canvas: true, menu: 'Edit', whenBound: true },
  modelRemove: { shortcut: { key: 'Backspace' }, selection: true, canvas: true, menu: 'Edit' },
  modelRename: { shortcut: { key: 'F2' }, selection: true, canvas: true, menu: 'Edit' },
  modelDuplicate: { shortcut: primary('D'), selection: true, canvas: true, menu: 'Edit' },
  modelGroup: { shortcut: primary('G'), selection: true, canvas: true, menu: 'Edit' },
  modelUngroup: { shortcut: primary('G', { shift: true }), selection: true, canvas: true, menu: 'Edit' },
  modelCopy: { shortcut: primary('C'), selection: true, canvas: true, menu: 'Edit', whenBound: true },
  modelCut: { shortcut: primary('X'), selection: true, canvas: true, menu: 'Edit', whenBound: true },
  modelPaste: { shortcut: primary('V'), selection: true, canvas: true, menu: 'Edit', whenBound: true },
  flip: { selection: true, menu: 'Edit' },
  arrange: { selection: true, menu: 'Edit' },
  enter: { selection: true, view: true, menu: 'Edit' },
  leave: { shortcut: primary('ArrowUp'), selection: true, view: true, canvas: true, menu: 'Edit' },
  addDelay: { selection: true, menu: 'Edit' },
  addHold: { selection: true, menu: 'Edit' },
  addIntervention: { selection: true, menu: 'Edit' },
  addProbe: { selection: true, menu: 'Edit' },
  addWaypoint: { selection: true, menu: 'Edit' },
  removeWaypoint: { selection: true, menu: 'Edit' },
  keepResult: { selection: true, menu: 'Edit' },
  stopKeepingResult: { selection: true, menu: 'Edit' },
  removeKeptResult: { selection: true, menu: 'Edit' },
  commandPalette: { shortcut: primary('K'), glyph: 'CommandGlyph', view: true, menu: 'View' },
  showMap: { shortcut: primary('1', { control: true }), view: true, menu: 'View' },
  showBoth: { shortcut: primary('2', { control: true }), view: true, menu: 'View' },
  showDetails: { shortcut: primary('3', { control: true }), view: true, menu: 'View' },
  showSteps: { shortcut: primary('S', { control: true }), glyph: 'PanelLeft', view: true, menu: 'View' },
  showDrawer: { shortcut: primary('0'), glyph: 'PanelLeft', view: true, menu: 'View' },
  showInspector: { shortcut: primary('0', { alt: true }), glyph: 'PanelRight', view: true, menu: 'View' },
  splitDetails: { shortcut: primary('\\'), view: true, menu: 'View' },
  switchSlot: { shortcut: primary('\\', { alt: true }), view: true, menu: 'View' },
  ...viewRecords,
  back: { shortcut: primary('['), glyph: 'ArrowLeft', view: true, menu: 'View' },
  forward: { shortcut: primary(']'), glyph: 'ArrowRight', view: true, menu: 'View' },
  nextRegion: { shortcut: { key: 'F6' }, view: true, menu: 'View' },
  previousRegion: { shortcut: { key: 'F6', shift: true }, view: true, menu: 'View' },
  clearFocus: { shortcut: { key: 'Escape' }, menu: 'View', accelerator: false },
  collapseAll: { selection: true, menu: 'View' },
  lock: { selection: true, menu: 'View' },
  fitView: { view: true, menu: 'View' },
  zoomIn: { view: true, menu: 'View' },
  zoomOut: { view: true, menu: 'View' },
  activity: { view: true, menu: 'View' },
  problems: { view: true, menu: 'View' },
  retry: { menu: 'View' },
  ...appearanceRecords,
  run: { shortcut: primary('R'), glyph: 'Play', selection: true, menu: 'Run' },
  runUntil: { glyph: 'ArrowRightToLine', selection: true, menu: 'Run' },
  runAgain: { glyph: 'RotateCw', selection: true, menu: 'Run' },
  runWithChanges: { glyph: 'SlidersHorizontal', selection: true, menu: 'Run' },
  stop: { shortcut: primary('.'), glyph: 'Square', selection: true, menu: 'Run', job: 'checkpoint' },
  resume: { glyph: 'StepForward', selection: true, menu: 'Run', job: 'resume' },
  resumeUntil: { glyph: 'ChevronLast', selection: true, menu: 'Run' },
  forceStop: { glyph: 'OctagonX', selection: true, menu: 'Run', job: 'force' },
  openRun: { glyph: 'SquareArrowOutUpRight', selection: true, menu: 'Run' },
  promoteSideRun: { selection: true, menu: 'Run' },
  dismissSideRun: { selection: true, menu: 'Run' },
  dismissAllRuns: { menu: 'Run' },
  recomputeResult: { selection: true, menu: 'Run' },
  newStep: { selection: true, menu: 'Plan' },
  newSweep: { selection: true, menu: 'Plan' },
  useSet: { selection: true, menu: 'Plan' },
  pivot: { glyph: 'Grid2x2', selection: true, menu: 'Plan' },
  isolate: { shortcut: { key: 'I' }, selection: true, view: true, canvas: true },
  showAllSteps: { shortcut: { key: 'Escape' }, view: true },
  renameStep: { shortcut: { key: 'F2' }, selection: true, canvas: true },
  renameElement: { shortcut: { key: 'F2' }, selection: true, canvas: true },
  selectTool: { shortcut: { key: 'V' }, view: true },
  relate: { shortcut: { key: 'R' }, view: true },
  removePastResults: { shortcut: primary('Backspace', { alt: true }) },
  useSetInTrials: { selection: true },
  duplicateStep: { selection: true },
  editBaseRuns: { selection: true },
  setBaseOptional: { selection: true },
  duplicateRun: { selection: true },
  export: {},
  removeValue: {},
  addEntry: {},
  split: { selection: true },
  merge: { selection: true },
  saveSet: {},
  inlineSet: {},
  toField: {},
  toSweep: {},
  followRun: {},
  showKeep: {},
  restoreRemoval: {},
  emptyTrash: {},
  addGuard: {},
  removeGuard: {},
  pin: { view: true },
  dismiss: {},
  group: { selection: true },
  ungroup: { selection: true },
  renameGroup: {},
  moveGroup: {},
  collapseGroup: { view: true },
  closeOtherGroups: { view: true },
  hideGroup: {},
  portTypes: { view: true },
  addText: { selection: true },
  addFigure: { selection: true },
  addTable: { selection: true },
  editBlockRuns: { selection: true },
  editRepeatLayout: { selection: true },
  moveEarlier: { selection: true },
  moveLater: { selection: true },
  remove: { selection: true },
  isolateUpstream: { selection: true, view: true },
  isolateDownstream: { selection: true, view: true },
  unfold: { view: true },
  openProject: { fileShortcut: primary('O') },
  closeProject: { fileShortcut: primary('W') },
  editHelp: { view: true },
} satisfies Record<string, CommandRecord>;

export type StudioCommandId = keyof typeof records;

/** The record of each command. */
export const commandRecords: Readonly<Record<StudioCommandId, CommandRecord>> = records;

function commandShortcut(id: StudioCommandId): Shortcut | undefined {
  const { shortcut, fileShortcut } = commandRecords[id];
  return shortcut ?? (globalThis.window?.__FEEDBAX_STUDIO_MENU__ ? fileShortcut : undefined);
}

/** Each command that has a key, by its shown name and key, once each, in the records' order. */
export function studioShortcuts() {
  const rows = new Map<string, ReturnType<typeof studioLabel> & { keys: string }>();
  for (const id of Object.keys(commandRecords) as StudioCommandId[]) {
    const shortcut = commandShortcut(id);
    if (!shortcut) continue;
    const row = { ...studioLabel(id), keys: shortcutLabel(shortcut) };
    rows.set(JSON.stringify([row.label, row.keys]), row);
  }
  return [...rows.values()];
}

/**
 * A window-shell command in Studio's vocabulary. Whether it is enabled says whether it applies to what is selected; the
 * workspace being unsettled disables nothing. `run` runs it, or holds it until the workspace settles and runs it then
 * if it still applies.
 */
export type StudioCommand = Command<StudioCommandId> & {
  readonly name: StudioNameId;
  /** The accessible name, with the command's subject. */
  readonly label: string;
  readonly glyph?: LucideIcon;
  readonly selectionScoped: boolean;
  /** The object it acts on, such as a step's key, when it acts on one. */
  readonly instance?: string;
  /** What its accessible name adds to its name, such as the group it puts steps in. */
  readonly subject?: string;
};

interface BindingOptions {
  enabled?: boolean;
  /** Why the command does not apply; a command with a reason is not enabled. */
  reason?: string;
  name?: StudioNameId;
  subject?: string;
  keyboard?: boolean;
  glyph?: LucideIcon;
  /**
   * The object the command acts on, such as a step's key or a slot. A gesture held on the command resolves by it rather
   * than by the subject, which is a shown name and can change before the gesture runs.
   */
  instance?: string;
  /** The steps it reads: a gesture made on it waits while one is pending, and is dropped if one has failed. */
  reads?: Reads;
  /** Whether a gesture made on it also waits for a status not yet known that is not a step's. */
  awaits?: boolean;
}

function studioCommand<Id extends StudioCommandId>(
  id: Id, perform: () => void, options: BindingOptions, bound: boolean,
): StudioCommand & { readonly id: Id } {
  const record: CommandRecord = commandRecords[id];
  const { name = id, subject, keyboard = true, glyph = record.glyph && glyphs[record.glyph], instance = '', reason } = options;
  const enabled = reason === undefined && (options.enabled ?? true);
  const shortcut = commandShortcut(id);
  const label = studioAccessibleName(name, subject);
  const command = {
    id, name, ...enabled ? { enabled } : { enabled, reason }, selectionScoped: !!record.selection,
    shortcut: keyboard ? shortcut : undefined, title: studioName(name), label, glyph, instance: instance || undefined, subject,
    run: () => invokeGesture(command),
  } as StudioCommand & { readonly id: Id };
  const key = bound ? JSON.stringify([id, name, instance || label]) : '';
  bindGesture(command, key, { enabled, reads: options.reads, awaits: options.awaits, perform }, !!record.view);
  return command;
}

/** A command of the current state; a gesture held under it runs the latest binding of the same command. */
export function bindStudioCommand<Id extends StudioCommandId>(
  id: Id, perform: () => void, options: BindingOptions = {},
): StudioCommand & { readonly id: Id } {
  return studioCommand(id, perform, options, true);
}

/** A command shown where nothing binds it; it never applies, and a held gesture never resolves to it. */
export function unboundStudioCommand<Id extends StudioCommandId>(id: Id): StudioCommand & { readonly id: Id } {
  return studioCommand(id, () => {}, { enabled: false }, false);
}

/** `latest`, or `held` made to do what `latest` does when every control draws the two the same. */
export function keptCommand<C extends StudioCommand>(held: C | undefined, latest: C): C {
  const names = Object.keys(latest) as (keyof C)[];
  if (!held || names.length !== Object.keys(held).length ||
      names.some((name) => name !== 'run' && held[name] !== latest[name])) return latest;
  rebindGesture(held, latest);
  return held;
}

/** A command's tip: its name, with its reason when it does not apply. */
export function commandTipName(command: Pick<Command, 'title' | 'reason'>) {
  return command.reason === undefined ? command.title : studioFormat('reasonedName', { name: command.title, reason: command.reason });
}

export function commandAttributes(command: StudioCommand, placement?: 'bottom' | 'right') {
  return {
    ...shellCommandAttributes(command, { placement, tip: commandTipName(command) }),
    ...helpAttributes(command.name),
    'data-command-instance': command.instance,
  };
}

/** A command's attributes for a control whose accessible name says more than the command's, such as a count. */
export function commandTip(command: StudioCommand, placement?: 'bottom' | 'right') {
  const { 'aria-label': _, ...attributes } = commandAttributes(command, placement);
  return attributes;
}

/**
 * Whether a control took the key for itself. Base UI cancels every key but Tab on a disabled control that keeps
 * focus, before any handler of ours runs; that cancel does not mean the control used the key.
 */
export function keyHandled(event: KeyboardEvent) {
  if (!event.defaultPrevented) return false;
  return !(event.target instanceof Element && event.target.matches('[aria-disabled="true"][data-disabled]'));
}

export function studioCommandContext(target: EventTarget | null, paletteOpen: boolean) {
  const element = target instanceof Element ? target : null;
  return {
    paletteOpen,
    dialog: !!element?.closest('dialog, [role="dialog"]'),
    editable: !!element?.closest('input, textarea, select, [contenteditable="true"]'),
    activity: !!element?.closest('[data-studio-activity-panel]'),
  };
}

/** Inside a text field, window commands still run from their chords; text-editing chords and canvas commands do not. */
export function commandInContext(command: StudioCommand, context: ReturnType<typeof studioCommandContext>) {
  if (context.dialog && !(context.paletteOpen && command.id === 'commandPalette')) return false;
  const shortcut = commandShortcut(command.id);
  if (context.editable && (commandRecords[command.id].canvas || (shortcut && editsText(shortcut)))) return false;
  return !(context.activity && command.selectionScoped);
}

export function jobAllowsCommand(job: { allowed_actions?: readonly string[] }, command: 'stop' | 'forceStop' | 'resume') {
  return !!job.allowed_actions?.includes(commandRecords[command].job!);
}
