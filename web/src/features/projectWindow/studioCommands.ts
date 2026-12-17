import {
  commandAttributes as shellCommandAttributes, editsText, shortcutLabel, type Command, type Shortcut,
} from '@window-shell/browser/commands';
import {
  ArrowLeft, ArrowRight, ArrowRightToLine, ChevronLast, Command as CommandGlyph, Grid2x2, OctagonX, PanelLeft, PanelRight, Play, RotateCw, SlidersHorizontal, Square, SquareArrowOutUpRight, StepForward,
  type LucideIcon,
} from 'lucide-react';
import { studioAccessibleName, studioFormat, studioName, type StudioNameId } from '@/components/activity/studioVocabulary';
import type { AppearanceCommandId } from '@/appearance/appearance';
import { studioLabel } from '@/help/StudioName';
import { helpAttributes } from '@/help/studioHelp';
import { bindGesture, invokeGesture, rebindGesture, type HeldTarget } from './heldGestures';
import { projectWindowViews, type ProjectWindowView } from './projectWindowState';

const primary = (key: string, modifiers: Omit<Shortcut, 'key' | 'primary'> = {}): Shortcut => ({
  key, primary: true, ...modifiers,
});

const shortcuts = {
  commandPalette: primary('K'),
  settings: primary(','),
  undo: primary('Z'),
  redo: primary('Z', { shift: true }),
  run: primary('R'),
  stop: primary('.'),
  showMap: primary('1', { control: true }),
  showBoth: primary('2', { control: true }),
  showDetails: primary('3', { control: true }),
  showSteps: primary('S', { control: true }),
  showDrawer: primary('0'),
  showInspector: primary('0', { alt: true }),
  splitDetails: primary('\\'),
  switchSlot: primary('\\', { alt: true }),
  back: primary('['),
  forward: primary(']'),
  nextRegion: { key: 'F6' },
  previousRegion: { key: 'F6', shift: true },
  clearFocus: { key: 'Escape' },
  isolate: { key: 'I' },
  showAllSteps: { key: 'Escape' },
  addComponent: { key: 'A', shift: true },
  modelSelectAll: primary('A'),
  modelRemove: { key: 'Backspace' },
  renameStep: { key: 'F2' },
  renameElement: { key: 'F2' },
  modelRename: { key: 'F2' },
  modelDuplicate: primary('D'),
  modelGroup: primary('G'),
  modelUngroup: primary('G', { shift: true }),
  modelCopy: primary('C'),
  modelCut: primary('X'),
  modelPaste: primary('V'),
  leave: primary('ArrowUp'),
  selectTool: { key: 'V' },
  relate: { key: 'R' },
  removePastResults: primary('Backspace', { alt: true }),
} satisfies Partial<Record<StudioNameId, Shortcut>>;

/** Keys of the desktop app's File menu, which owns them; in a browser the browser owns them, so these have none. */
export const nativeFileShortcuts = {
  openProject: primary('O'),
  closeProject: primary('W'),
} satisfies Partial<Record<StudioNameId, Shortcut>>;

const glyphs: Partial<Record<StudioCommandId, LucideIcon>> = {
  back: ArrowLeft,
  forward: ArrowRight,
  showSteps: PanelLeft,
  commandPalette: CommandGlyph,
  showDrawer: PanelLeft,
  showInspector: PanelRight,
  run: Play,
  stop: Square,
  forceStop: OctagonX,
  resume: StepForward,
  runAgain: RotateCw,
  runUntil: ArrowRightToLine,
  resumeUntil: ChevronLast,
  runWithChanges: SlidersHorizontal,
  openRun: SquareArrowOutUpRight,
  pivot: Grid2x2,
};

export type StudioCommandId = keyof typeof shortcuts | ProjectWindowView | AppearanceCommandId |
  'newStep' | 'newSweep' | 'useSet' | 'useSetInTrials' | 'duplicateStep' | 'editBaseRuns' | 'setBaseOptional' | 'duplicateRun' | 'export' | 'removeValue' | 'addEntry' | 'split' | 'merge' | 'saveSet' | 'inlineSet' | 'toField' | 'toSweep' | 'followRun' | 'openRun' | 'resume' | 'runAgain' | 'runUntil' | 'resumeUntil' | 'runWithChanges' | 'promoteSideRun' | 'dismissSideRun' | 'keepResult' | 'stopKeepingResult' | 'showKeep' | 'removeKeptResult' | 'recomputeResult' | 'restoreRemoval' | 'emptyTrash' | 'addGuard' | 'removeGuard' | 'forceStop' | 'activity' | 'problems' | 'retry' |
  'pivot' | 'pin' | 'dismiss' | 'dismissAllRuns' | 'connectPorts' | 'group' | 'ungroup' | 'renameGroup' | 'moveGroup' | 'collapseGroup' | 'closeOtherGroups' | 'hideGroup' |
  'flip' | 'arrange' | 'enter' | 'collapseAll' | 'lock' | 'portTypes' | 'addDelay' | 'addHold' | 'addIntervention' | 'addProbe' | 'addWaypoint' | 'removeWaypoint' |
  'addText' | 'addFigure' | 'addTable' | 'editBlockRuns' | 'editRepeatLayout' | 'moveEarlier' | 'moveLater' | 'remove' |
  'isolateUpstream' | 'isolateDownstream' | 'unfold' |
  'fitView' | 'zoomIn' | 'zoomOut' | 'rename' | 'openProject' | 'closeProject' | 'editHelp';

const selectionCommands = new Set<StudioCommandId>([
  'run', 'runAgain', 'runUntil', 'runWithChanges', 'promoteSideRun', 'dismissSideRun', 'keepResult', 'stopKeepingResult', 'removeKeptResult', 'recomputeResult', 'stop', 'forceStop', 'resume', 'resumeUntil', 'openRun', 'newStep', 'newSweep', 'useSet', 'useSetInTrials', 'pivot',
  'addComponent', 'connectPorts', 'addText', 'addFigure', 'addTable', 'editBlockRuns', 'editRepeatLayout', 'moveEarlier', 'moveLater', 'remove',
  'flip', 'arrange', 'enter', 'leave', 'collapseAll', 'lock', 'addDelay', 'addHold', 'addIntervention', 'addProbe', 'addWaypoint', 'removeWaypoint',
  'renameStep', 'renameElement', 'duplicateStep', 'editBaseRuns', 'setBaseOptional', 'duplicateRun', 'split', 'merge', 'group', 'ungroup', 'modelSelectAll', 'modelRemove', 'modelRename', 'modelDuplicate', 'modelGroup', 'modelUngroup',
  'modelCopy', 'modelCut', 'modelPaste', 'isolate', 'isolateUpstream', 'isolateDownstream',
]);

/**
 * Commands that change only how the window shows the workspace, such as which view, region or Model graph it shows.
 * They read nothing the workspace is settling, so one runs at once while the workspace is unsettled, unless a gesture
 * made before it is still held.
 */
const viewCommands = new Set<StudioCommandId>([
  ...projectWindowViews, 'commandPalette', 'settings', 'showMap', 'showBoth', 'showDetails', 'showSteps', 'showDrawer',
  'showInspector', 'splitDetails', 'switchSlot', 'pin', 'back', 'forward', 'nextRegion', 'previousRegion', 'activity', 'problems',
  'fitView', 'zoomIn', 'zoomOut', 'enter', 'leave', 'selectTool', 'relate', 'portTypes', 'editHelp',
  'isolate', 'isolateUpstream', 'isolateDownstream', 'showAllSteps', 'unfold', 'collapseGroup', 'closeOtherGroups',
]);

function commandShortcut(id: StudioCommandId): Shortcut | undefined {
  const viewPosition = projectWindowViews.indexOf(id as ProjectWindowView) + 1;
  return (shortcuts as Partial<Record<StudioCommandId, Shortcut>>)[id] ??
    (globalThis.window?.__FEEDBAX_STUDIO_MENU__ ? (nativeFileShortcuts as Partial<Record<StudioCommandId, Shortcut>>)[id] : undefined) ??
    (viewPosition > 0 && viewPosition <= 9 ? primary(String(viewPosition)) : undefined);
}

/** Each command that has a key, by its shown name and key, once each: the views first, then the others. */
export function studioShortcuts() {
  const ids = [
    ...projectWindowViews, ...Object.keys(shortcuts) as (keyof typeof shortcuts)[],
    ...Object.keys(nativeFileShortcuts) as (keyof typeof nativeFileShortcuts)[],
  ];
  const rows = new Map<string, ReturnType<typeof studioLabel> & { keys: string }>();
  for (const id of ids) {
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
  /** How a gesture made on the command is held, when not only until the workspace settles. */
  hold?: HeldTarget['hold'];
}

function studioCommand<Id extends StudioCommandId>(
  id: Id, perform: () => void, options: BindingOptions, bound: boolean,
): StudioCommand & { readonly id: Id } {
  const { name = id, subject, keyboard = true, glyph = glyphs[id], instance = '', reason } = options;
  const enabled = reason === undefined && (options.enabled ?? true);
  const shortcut = commandShortcut(id);
  const label = studioAccessibleName(name, subject);
  const command = {
    id, name, ...enabled ? { enabled } : { enabled, reason }, selectionScoped: selectionCommands.has(id),
    shortcut: keyboard ? shortcut : undefined, title: studioName(name), label, glyph, instance: instance || undefined, subject,
    run: () => invokeGesture(command),
  } as StudioCommand & { readonly id: Id };
  const key = bound ? JSON.stringify([id, name, instance || label]) : '';
  bindGesture(command, key, { enabled, hold: options.hold, perform }, viewCommands.has(id));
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

/** Commands that act on a canvas's selection; a focused text field keeps their keys. */
const canvasCommands = new Set<StudioCommandId>([
  'renameStep', 'renameElement', 'isolate', 'addComponent', 'leave', 'modelSelectAll', 'modelRemove', 'modelRename', 'modelDuplicate', 'modelGroup',
  'modelUngroup', 'modelCopy', 'modelCut', 'modelPaste',
]);

/** Inside a text field, window commands still run from their chords; text-editing chords and canvas commands do not. */
export function commandInContext(command: StudioCommand, context: ReturnType<typeof studioCommandContext>) {
  if (context.dialog && !(context.paletteOpen && command.id === 'commandPalette')) return false;
  const shortcut = commandShortcut(command.id);
  if (context.editable && (canvasCommands.has(command.id) || (shortcut && editsText(shortcut)))) return false;
  return !(context.activity && command.selectionScoped);
}

const jobAction = { stop: 'checkpoint', forceStop: 'force', resume: 'resume' } as const;

export function jobAllowsCommand(job: { allowed_actions?: readonly string[] }, command: keyof typeof jobAction) {
  return !!job.allowed_actions?.includes(jobAction[command]);
}
