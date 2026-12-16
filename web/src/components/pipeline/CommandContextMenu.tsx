import { createContext, useContext, useRef, type KeyboardEvent, type ReactElement, type SyntheticEvent } from 'react';
import { studioName } from '@/components/activity/studioVocabulary';
import {
  ContextMenu, ContextMenuContent, ContextMenuTrigger, MenuItem, MenuSubmenu, openContextMenu, opensContextMenu,
} from '@/components/ui/Menu';
import type { PlanRunView, PlanStepView } from '@/features/pipeline/planView';
import { useCommandSource } from '@/features/projectWindow/heldGestures';
import { shortcutLabel } from '@window-shell/browser/commands';
import type { StudioCommand } from '@/features/projectWindow/studioCommands';
import { StudioName } from '@/help/StudioName';

/** The commands on a set of runs, with the element they were invoked from. */
export type RunMenu = (runs: readonly PlanRunView[], anchor: Element | undefined) => readonly StudioCommand[];

/** A step's commands; `rename` starts renaming it on the surface the menu opened on. */
export type StepMenu = (step: PlanStepView, rename?: StepRename) => readonly StudioCommand[];
export interface StepRename {
  readonly start: () => void;
  /** The surface renaming starts on, which tells apart the Rename Step of each surface. */
  readonly surface: string;
}

/**
 * A new value each time the region of a menu is drawn. An open menu reads its commands again then, though the thing it
 * is of is not drawn again.
 */
export const MenuRegion = createContext<object | undefined>(undefined);

/**
 * A menu's items, read when the menu draws them. Several commands of one id, such as Group into each group, are one
 * item whose menu lists their subjects, or the name of one without a subject.
 */
export function CommandMenuItems({ commands }: { commands: () => readonly StudioCommand[] }) {
  useContext(MenuRegion);
  const byId = new Map<StudioCommand['id'], StudioCommand[]>();
  for (const command of commands()) (byId.get(command.id) ?? byId.set(command.id, []).get(command.id)!).push(command);
  return [...byId.values()].map(([command, ...others]) => !others.length ? (
    <MenuItem key={command.id} data-command-id={command.id} disabled={!command.enabled} onClick={command.run}
      shortcut={command.shortcut && shortcutLabel(command.shortcut)}>
      <StudioName id={command.name} />
    </MenuItem>
  ) : (
    <MenuSubmenu key={command.id} data-command-id={command.id} label={studioName(command.id)} help={command.id}>
      {[command, ...others].map((each) => (
        <MenuItem key={each.instance ?? each.label} data-command-instance={each.instance} disabled={!each.enabled} onClick={each.run}>
          {each.subject ?? <StudioName id={each.name} />}
        </MenuItem>
      ))}
    </MenuSubmenu>
  ));
}

/** Opens the context menu of the focused element from the keyboard; the caller passes it the key down. */
export function contextMenuKey(event: KeyboardEvent) {
  if (!opensContextMenu(event)) return false;
  event.preventDefault();
  event.stopPropagation();
  openContextMenu(event.currentTarget);
  return true;
}

const stop = (event: SyntheticEvent) => event.stopPropagation();

/** The context menu of a thing: the commands that take it, opened by a right-click or the context menu keys. */
export function CommandContextMenu({ commands, trigger, focusAfter, onOpen }: {
  commands?: (anchor: Element | undefined) => readonly StudioCommand[];
  trigger: ReactElement;
  /** Called as the menu opens, before its commands are read: a thing outside the selection is selected first. */
  onOpen?: () => void;
  /** Where the chosen command wants the keyboard once the menu has closed; the open menu keeps it from going sooner. */
  focusAfter?: () => HTMLElement | null;
}) {
  const anchor = useRef<Element>(undefined);
  useCommandSource(commands && (() => commands(anchor.current)));
  if (!commands) return trigger;
  return (
    <ContextMenu onOpenChange={(open) => { if (open) onOpen?.(); }} onOpenChangeComplete={(open) => {
      const target = open ? null : focusAfter?.();
      // The closed menu keeps the page inert until it unmounts, which follows this callback.
      if (target) requestAnimationFrame(() => target.focus());
    }}>
      <ContextMenuTrigger render={trigger} onKeyDown={contextMenuKey}
        onContextMenu={(event) => { anchor.current = event.currentTarget; }} />
      <ContextMenuContent>
        {/* React carries a portal's events to the trigger's ancestors; a canvas node would take the item's click. */}
        <div className="contents" onClick={stop} onPointerDown={stop} onMouseDown={stop} onDoubleClick={stop}>
          <CommandMenuItems commands={() => commands(anchor.current)} />
        </div>
      </ContextMenuContent>
    </ContextMenu>
  );
}
