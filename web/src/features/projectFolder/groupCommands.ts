import { studioAccessibleName, studioFormat, studioName } from '@/components/activity/studioVocabulary';
import {
  changedGroup, closedOtherGroups, dissolvedGroup, everyGroup, groupAt, groupDestinations, groupText, movedGroup, movedInto,
  renamedGroup, samePath, sharedPath, withGroupsOpen, type GroupPath, type MapGroup, type OpenedGroups, type Regrouping,
} from '@/components/pipeline/mapGroups';
import type { PlanStepView } from '@/features/pipeline/planView';
import { bindStudioCommand, type StudioCommand } from '@/features/projectWindow/studioCommands';
import type { GroupPresentation } from '@/generated/studioContracts';

/** How the group commands change the project. */
export interface GroupEditing {
  /** The plan's steps, in the author's order. */
  readonly steps: readonly PlanStepView[];
  /** The top-level groups, each holding its child groups. */
  readonly groups: readonly MapGroup[];
  /** Whether the project can be edited. */
  readonly editable: boolean;
  /** Changes steps' paths (empty for none), with the presentation's tree when given, as one edit named `name`. */
  regroup(name: string, change: Pick<Regrouping, 'steps'> & Partial<Pick<Regrouping, 'groups'>>): void;
  /** Writes the presentation's tree of groups. */
  present(groups: readonly GroupPresentation[]): void;
  /** The groups the window opened or closed against the default. */
  readonly opened: OpenedGroups;
  /** Keeps which groups are open, in the window's arrangement; the project is not changed. */
  open(opened: OpenedGroups): void;
  /** Starts renaming a group where its heading is drawn. */
  startRename(group: GroupPath): void;
}

/** The first of "Group 1", "Group 2", … that no child of the group at `parent` has. */
function newGroupName(groups: readonly MapGroup[], parent: GroupPath) {
  const siblings = parent.length ? groupAt(groups, parent)?.groups ?? [] : groups;
  const taken = new Set(siblings.map(({ name }) => name));
  let count = 1;
  while (taken.has(studioFormat('numberedGroup', { count }))) count += 1;
  return studioFormat('numberedGroup', { count });
}

/** A group as a command names it: its path, joined. */
const subjectOf = (path: GroupPath) => groupText(path);
const instanceOf = (path: GroupPath) => JSON.stringify(path);

/** Close Other Groups on the group at `path`, or on the steps it is the deepest group holding (the top level for none). */
const closeOtherGroups = (editing: GroupEditing, path: GroupPath) =>
  bindStudioCommand('closeOtherGroups', () => editing.open(closedOtherGroups(editing.groups, editing.opened, path)), {
    ...path.length && { subject: subjectOf(path) }, instance: instanceOf(path),
  });

/**
 * New Group (a child of the deepest group holding every selected step), Group into each existing group that does not
 * already hold them all, Ungroup (each one level out), and Close Other Groups, on the selected steps.
 */
export function stepGroupCommands(editing: GroupEditing, selected: readonly PlanStepView[]): StudioCommand[] {
  if (!selected.length) return [];
  const ids = selected.map(({ id }) => id);
  const into = (path: GroupPath) => editing.regroup(studioAccessibleName('group', subjectOf(path)), { steps: new Map(ids.map((id) => [id, path])) });
  const parent = sharedPath(selected);
  const grouped = selected.filter(({ group }) => group?.length);
  return [
    bindStudioCommand('group', () => {
      const path = [...parent, newGroupName(editing.groups, parent)];
      into(path);
      editing.startRename(path);
    }, { name: 'newGroup', instance: JSON.stringify([null, ids]), enabled: editing.editable }),
    ...everyGroup(editing.groups).filter(({ path }) => !selected.every(({ group }) => samePath(group ?? [], path)))
      .map(({ path }) => bindStudioCommand('group', () => into(path), {
        subject: subjectOf(path), instance: JSON.stringify([path, ids]), enabled: editing.editable,
      })),
    ...grouped.length ? [bindStudioCommand('ungroup', () => editing.regroup(studioAccessibleName('ungroup'), {
      steps: new Map(grouped.map(({ id, group }) => [id, group!.slice(0, -1)])),
    }), { instance: JSON.stringify(ids), enabled: editing.editable })] : [],
    ...editing.groups.length ? [closeOtherGroups(editing, parent)] : [],
  ];
}

/**
 * The commands on a group's heading: Rename, Collapse or Expand, Close Other Groups, Hide or Show, its order among its
 * siblings, Move Group to each destination, Ungroup.
 */
export function groupCommands(editing: GroupEditing, group: MapGroup): StudioCommand[] {
  const { steps, groups } = editing;
  const { path } = group;
  const subject = subjectOf(path);
  const instance = instanceOf(path);
  const earlier = movedGroup(groups, steps, path, -1);
  const later = movedGroup(groups, steps, path, 1);
  return [
    bindStudioCommand('renameGroup', () => editing.startRename(path), { subject, instance, enabled: editing.editable }),
    bindStudioCommand('collapseGroup', () => editing.open(withGroupsOpen(groups, editing.opened, [[path, group.collapsed]])), {
      name: group.collapsed ? 'expandGroup' : 'collapseGroup', subject, instance, enabled: !group.hidden,
    }),
    closeOtherGroups(editing, path),
    bindStudioCommand('hideGroup', () => editing.present(changedGroup(groups, steps, path, { hidden: !group.hidden })), {
      name: group.hidden ? 'showGroup' : 'hideGroup', subject, instance,
    }),
    bindStudioCommand('moveEarlier', () => earlier && editing.present(earlier), { subject, instance, enabled: !!earlier }),
    bindStudioCommand('moveLater', () => later && editing.present(later), { subject, instance, enabled: !!later }),
    ...groupDestinations(groups, path).map((destination) => bindStudioCommand('moveGroup', () => editing.regroup(
      studioAccessibleName('moveGroup', subject), movedInto(groups, steps, path, destination),
    ), {
      subject: studioFormat('movedGroup', { group: subject, destination: destination.length ? subjectOf(destination) : studioName('topLevel') }),
      instance: JSON.stringify([path, destination]), enabled: editing.editable,
    })),
    bindStudioCommand('ungroup', () => editing.regroup(studioAccessibleName('ungroup', subject), dissolvedGroup(groups, steps, path)), {
      subject, instance: JSON.stringify([path]), enabled: editing.editable,
    }),
  ];
}

/** Renames a group: every step beneath it takes the new name in its path, and the presentation keeps its place and state. */
export function renameGroup(editing: GroupEditing, path: GroupPath, to: string) {
  const name = to.trim();
  if (!name || name === path[path.length - 1]) return;
  editing.regroup(studioAccessibleName('renameGroup', subjectOf(path)), renamedGroup(editing.groups, editing.steps, path, name));
}
