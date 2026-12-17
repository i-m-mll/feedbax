import clsx from 'clsx';
import { useStore } from '@xyflow/react';
import type { ReactNode } from 'react';
import { studioAccessibleName, studioFormat, type StudioResultState } from '@/components/activity/studioVocabulary';
import { Card, CardHead } from '@/components/ui/Card';
import { Button } from '@/components/ui/Button';
import { primaryText } from '@/components/ui/styles';
import type { PlanStepView } from '@/features/pipeline/planView';
import { commandTip, type StudioCommand } from '@/features/projectWindow/studioCommands';
import { CommandContextMenu } from './CommandContextMenu';
import { groupText, mapGroupId, type GroupPath, type MapFold, type MapGroup } from './mapGroups';
import { compactMapCardWidth, mapAnchor, mapCardWidth } from './pipelineMapLayout';
import { mapFrameTitle, type MapBox } from './pipelineMapPlacement';

/** Every step beneath a group taken together: their runs and their summed status counts, unread while any step's are. */
export function groupStep(group: MapGroup): Pick<PlanStepView, 'statusCounts' | 'runs' | 'refusal'> {
  const runs = group.allSteps.flatMap((step) => step.runs);
  if (group.allSteps.some(({ statusCounts }) => !statusCounts)) return { runs };
  const statusCounts: Partial<Record<StudioResultState, number>> = {};
  for (const { statusCounts: counts } of group.allSteps) {
    for (const [status, count] of Object.entries(counts!) as [StudioResultState, number][]) {
      statusCounts[status] = (statusCounts[status] ?? 0) + count;
    }
  }
  return { runs, statusCounts };
}

/**
 * The scale of a group's title: a top-level group's is drawn at its natural size on screen, whatever the map's zoom; a
 * nested group's at the map's scale, so that zoomed out the titles do not overlap and the map reads as its top-level
 * groups.
 */
function useTitleScale(nested: boolean) {
  return useStore((state) => nested ? 1 : 1 / state.transform[2]);
}

/** An expanded group: a titled frame around its cards and its child groups' frames. */
export function MapGroupFrame({ group, box, commands }: {
  group: MapGroup;
  box: MapBox;
  commands?: () => readonly StudioCommand[];
}) {
  const scale = useTitleScale(group.path.length > 1);
  return (
    <div data-map-frame={JSON.stringify(group.path)} className="pointer-events-none absolute left-0 top-0 rounded-lg border border-shell-divider bg-shell-foreground/[0.03]"
      style={{ transform: `translate(${box.x}px, ${box.y}px)`, width: box.width, height: box.height }}>
      <div className="absolute left-2 origin-bottom-left" style={{ bottom: `calc(100% - ${mapFrameTitle}px)`, transform: `scale(${scale})` }}>
        <CommandContextMenu commands={commands} trigger={
          <span role="heading" aria-level={3} className="nopan pointer-events-auto block whitespace-nowrap px-1 pb-1 text-sm font-semibold text-shell-muted">
            {group.name}
          </span>
        } />
      </div>
    </div>
  );
}

/**
 * A collapsed group: one card with its name, its step count and its steps' status counts, drawn with a stacked border
 * so that it is not taken for a step's card.
 */
export function CollapsedGroupCard({ group, compact, status, selected, select, expand, commands }: {
  group: MapGroup;
  compact: boolean;
  status: ReactNode;
  selected: boolean;
  select: (extend: boolean) => void;
  expand: () => void;
  commands?: () => readonly StudioCommand[];
}) {
  const id = mapGroupId(group.path);
  return (
    <Card data-map-card data-canvas-item data-map-step={id} data-map-group={JSON.stringify(group.path)} data-map-density={compact ? 'compact' : 'full'}
      selected={selected} role="article" aria-label={studioAccessibleName('group', group.name)}
      className="studio-map-card nopan pointer-events-auto text-sm"
      style={{ width: compact ? compactMapCardWidth : mapCardWidth }}>
      <CardHead className="relative flex items-center">
        <span aria-hidden="true" data-map-anchor={mapAnchor(id, 'in')} className="pointer-events-none absolute -left-px top-1/2" />
        <span aria-hidden="true" data-map-anchor={mapAnchor(id, 'out')} className="pointer-events-none absolute -right-px top-1/2" />
        <CommandContextMenu commands={commands} trigger={
          <Button variant="bare" size="content" align="start" data-canvas-focus
            className="studio-map-card__head flex min-w-0 flex-1 flex-col items-start px-3 py-2"
            aria-label={studioAccessibleName('select', group.name)} aria-pressed={selected}
            onClick={(event) => select(event.shiftKey || event.metaKey)} onDoubleClick={expand}>
            <span className={clsx(primaryText, 'font-medium')}>{group.name}</span>
            <span className="text-xs text-shell-muted">{studioFormat('stepCount', { count: group.allSteps.length })}</span>
          </Button>
        } />
      </CardHead>
      <div className="px-3 pb-2">{status}</div>
    </Card>
  );
}

/**
 * A fold of an isolated map: one card for steps of one group on one side of the step, with how many they are, and the
 * group's name where the card sits outside its frame. Choosing it draws its steps.
 */
/** What a fold's card says: its group's name where it sits outside the group's frame, and how many steps it holds. */
export function foldNames(fold: MapFold, within: GroupPath) {
  return { group: groupText(fold.path.slice(within.length)), count: studioFormat('moreSteps', { count: fold.steps.length }) };
}

export function FoldCard({ fold, within, compact, unfold }: {
  fold: MapFold;
  /** The path of the frame the card sits in. */
  within: GroupPath;
  compact: boolean;
  unfold: StudioCommand;
}) {
  const { group: name, count } = foldNames(fold, within);
  return (
    <Card data-map-card data-canvas-item data-map-step={fold.id} data-map-fold={fold.reach} data-map-density={compact ? 'compact' : 'full'}
      role="article" aria-label={studioAccessibleName('group', name ? `${name} ${count}` : count)}
      className="studio-map-card nopan pointer-events-auto border-dashed text-sm"
      style={{ width: compact ? compactMapCardWidth : mapCardWidth }}>
      <CardHead className="relative flex items-center">
        <span aria-hidden="true" data-map-anchor={mapAnchor(fold.id, 'in')} className="pointer-events-none absolute -left-px top-1/2" />
        <span aria-hidden="true" data-map-anchor={mapAnchor(fold.id, 'out')} className="pointer-events-none absolute -right-px top-1/2" />
        <CommandContextMenu commands={() => [unfold]} trigger={
          <Button variant="bare" size="content" align="start" data-canvas-focus {...commandTip(unfold)} disabled={!unfold.enabled}
            className="studio-map-card__head flex min-w-0 flex-1 flex-col items-start px-3 py-2" onClick={unfold.run}>
            {name && <span className={clsx(primaryText, 'font-medium')}>{name}</span>}
            <span className={name ? 'text-xs text-shell-muted' : clsx(primaryText, 'font-medium')}>{count}</span>
          </Button>
        } />
      </CardHead>
    </Card>
  );
}
