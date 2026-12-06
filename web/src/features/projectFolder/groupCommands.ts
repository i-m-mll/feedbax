import { studioAccessibleName, studioFormat } from '@/components/activity/studioVocabulary';
import { changedGroup, movedGroup, renamedGroup, type MapGroup } from '@/components/pipeline/mapGroups';
import type { PlanStepView } from '@/features/pipeline/planView';
import { bindStudioCommand, type StudioCommand } from '@/features/projectWindow/studioCommands';
import type { GroupPresentation } from '@/generated/studioContracts';

/** How the group commands change the project. */
export interface GroupEditing {
  /** The plan's steps, in the author's order. */
  readonly steps: readonly PlanStepView[];
  readonly groups: readonly MapGroup[];
  /** Whether the project can be edited. */
  readonly editable: boolean;
  /**
   * Puts steps in a group, or none, with the presentation's list of groups when given, as one edit named `name`.
   */
  regroup(name: string, steps: ReadonlyMap<string, string | null>, groups?: readonly GroupPresentation[]): void;
  /** Writes the presentation's list of groups. */
  present(groups: readonly GroupPresentation[]): void;
  /** Starts renaming a group where its heading is drawn. */
  startRename(group: string): void;
}

/** The first of "Group 1", "Group 2", … that no group has. */
function newGroupName(groups: readonly MapGroup[]) {
  const taken = new Set(groups.map(({ name }) => name));
  let count = 1;
  while (taken.has(studioFormat('numberedGroup', { count }))) count += 1;
  return studioFormat('numberedGroup', { count });
}

/** Group, into a new group or each existing one, and Ungroup, on the selected steps. */
export function stepGroupCommands(editing: GroupEditing, selected: readonly PlanStepView[]): StudioCommand[] {
  if (!selected.length) return [];
  const ids = selected.map(({ id }) => id);
  const into = (group: string | null) => bindStudioCommand('group', () => {
    const name = group ?? newGroupName(editing.groups);
    editing.regroup(studioAccessibleName('group', name), new Map(ids.map((id) => [id, name])));
    if (group === null) editing.startRename(name);
  }, {
    ...group === null ? { name: 'newGroup' } : { subject: group },
    instance: JSON.stringify([group, ids]), enabled: editing.editable,
  });
  const grouped = selected.filter(({ group }) => group);
  return [
    into(null),
    ...editing.groups.filter(({ name }) => !selected.every(({ group }) => group === name)).map(({ name }) => into(name)),
    ...grouped.length ? [bindStudioCommand('ungroup', () => editing.regroup(
      studioAccessibleName('ungroup'), new Map(grouped.map(({ id }) => [id, null])),
    ), { instance: JSON.stringify(ids), enabled: editing.editable })] : [],
  ];
}

/** The commands on a group's heading: Rename, Collapse or Expand, Hide or Show, its order among groups, Ungroup. */
export function groupCommands(editing: GroupEditing, group: MapGroup): StudioCommand[] {
  const { steps, groups } = editing;
  const instance = group.name;
  const move = (by: -1 | 1) => movedGroup(groups, steps, group.name, by);
  const earlier = move(-1);
  const later = move(1);
  return [
    bindStudioCommand('renameGroup', () => editing.startRename(group.name), { subject: group.name, instance, enabled: editing.editable }),
    bindStudioCommand('collapseGroup', () => editing.present(changedGroup(groups, steps, group.name, { collapsed: !group.collapsed })), {
      name: group.collapsed ? 'expandGroup' : 'collapseGroup', subject: group.name, instance, enabled: !group.hidden,
    }),
    bindStudioCommand('hideGroup', () => editing.present(changedGroup(groups, steps, group.name, { hidden: !group.hidden })), {
      name: group.hidden ? 'showGroup' : 'hideGroup', subject: group.name, instance,
    }),
    bindStudioCommand('moveEarlier', () => earlier && editing.present(earlier), { subject: group.name, instance, enabled: !!earlier }),
    bindStudioCommand('moveLater', () => later && editing.present(later), { subject: group.name, instance, enabled: !!later }),
    bindStudioCommand('ungroup', () => editing.regroup(
      studioAccessibleName('ungroup', group.name), new Map(group.steps.map(({ id }) => [id, null])),
    ), { subject: group.name, instance: JSON.stringify([group.name]), enabled: editing.editable }),
  ];
}

/** Renames a group: its steps take the new name, and the presentation keeps its place and state. */
export function renameGroup(editing: GroupEditing, from: string, to: string) {
  const name = to.trim();
  if (!name || name === from) return;
  const members = editing.steps.filter(({ group }) => group === from);
  editing.regroup(studioAccessibleName('renameGroup', from), new Map(members.map(({ id }) => [id, name])), renamedGroup(editing.groups, editing.steps, from, name));
}
