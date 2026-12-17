import { useQueries, useQuery, useQueryClient, type QueryClient } from '@tanstack/react-query';
import { useVirtualizer } from '@tanstack/react-virtual';
import { appTip } from '@window-shell/browser/tooltip';
import { ChevronDown, ChevronRight, MoreHorizontal, Plus } from 'lucide-react';
import { useCallback, useLayoutEffect, useRef, useState, type ReactNode } from 'react';
import clsx from 'clsx';
import { newestRead } from '@/api/queryClient';
import { call } from '@/api/request';
import { useAuthoringCatalog } from '@/api/studioAuthoring';
import { StudioRegion, studioReadState } from '@/components/activity/StudioRegion';
import {
  studioAccessibleName, studioFormat, studioName, studioReason, type StudioNameId,
} from '@/components/activity/studioVocabulary';
import { Button, IconButton } from '@/components/ui/Button';
import { ChangeMark, type ChangeLetter } from '@/components/ui/ChangeMark';
import { FieldProblem } from '@/components/ui/FieldProblem';
import { FieldRow } from '@/components/ui/FieldRow';
import { InlineEdit } from '@/components/ui/InlineEdit';
import { Inspector } from '@/components/ui/Inspector';
import { Menu, MenuContent, MenuItem, MenuTrigger } from '@/components/ui/Menu';
import { Section } from '@/components/ui/Section';
import { Select } from '@/components/ui/Select';
import {
  Table, TableAddColumn, TableCell, TableFieldCell, TableHeaderCell, TableHeaderRow, TableRow, TableRowHeader,
  type TableColumn,
} from '@/components/ui/Table';
import { Tree, type TreeNode } from '@/components/ui/Tree';
import { rawField } from '@/components/values/adapters/raw';
import type { FieldModel } from '@/components/values/fieldModel';
import { ValueField } from '@/components/values/ValueField';
import type { PlanStepView } from '@/features/pipeline/planView';
import { Drawer, DrawerSection, type DrawerSections } from '@/features/projectWindow/DrawerForms';
import type { ProjectWindowViewRegion } from '@/features/projectWindow/ProjectWindow';
import {
  stepKinds, type AuthoredExpressionValue, type Project, type StoredVariable, type StudioSetChange, type StudioSetPlacedMember,
  type StudioSetVariable, type StudioSetView, type StudioSetViewRequest, type StudioSavedTrainKey, type StudioSetViewEntry, type StudioTrialReset,
} from '@/generated/studioContracts';
import { StudioName, studioLabel } from '@/help/StudioName';
import { FamilyCount } from '../FamilyOver';
import { labelOf } from '../memberLabels';
import type { ProjectEditController } from '../projectEditController';
import type { SetAuthoring, SetCommand, SetEdited } from '../setAuthoring';
import { stepRead } from '../stepReads';
import { Initializes } from '../task/TaskVariables';
import { fits, sameType, startOf, typeName } from '../task/trialTask';
import type { EntryScope, SetShown } from './setShown';
import { entryOnModels, problemsByModel, projectSets, setSteps, stepSetUses, type SetUse } from './setReads';

type EntryCommand<K extends SetCommand['kind']> = Omit<Extract<SetCommand, { kind: K }>, 'step' | 'set' | 'entry' | 'kind'>;
/** A refusal's reason, or nothing once the edit is stored or kept. */
type Made = Promise<string | undefined>;

/** Everything the Set view draws from: the step, the Set shown on it, the selection's rows and how to change them. */
export interface SetViewModel {
  readonly editor: ProjectEditController;
  readonly project: Project;
  readonly step: PlanStepView;
  /** The plan's steps, which the Set's Steps list by their uses of it. */
  readonly steps: readonly PlanStepView[];
  readonly shown: SetShown;
  /** The rows the selection marks, and the entry in scope. */
  readonly marks: { readonly entries: ReadonlySet<string>; readonly scope?: EntryScope };
  readonly sets: SetAuthoring;
  /** Selects `entry`'s row, or, with null, none. A member's row selects its family. */
  readonly choose: (entry: string | null, member?: string) => void;
  /** Shows another Set. */
  readonly show: (shown: SetShown) => void;
  /** Goes to where the step's use of the Set is edited. */
  readonly goToUse: (use: SetUse) => void;
  /** Goes to a step's use of the Set from the Set's Steps. */
  readonly goToStep: (step: string) => void;
  /** Opens the Model view on a part an entry changes, scoped to that entry. */
  readonly openChange?: (entry: string, change: ModelChange) => void;
  /** The Model values a trial of the step starts from, which an entry's variables can initialize; none off a trial step. */
  readonly resets?: readonly StudioTrialReset[];
}

/** The entries of a Set a read asks for: a range of positions, or keys. */
export type SetEntries = NonNullable<StudioSetViewRequest['entries']>;

/** How many entries or members one read of a range asks for; a box asks for the ranges its rows in view fall in. */
const readRange = 64;

const setViewKey = (project: string, revision: string, step: string, set: string, run: StudioSavedTrainKey | undefined, entries: SetEntries) =>
  ['set-view', project, revision, step, set, run ?? null, entries] as const;

/**
 * The read of `entries` of Set `set`'s projection on step `step`'s Model, made while `set` is given; with `run`, the
 * first of the selected runs, its uses in trials are those runs'.
 */
export function useSetProjectionOn(
  editor: ProjectEditController, step: string, set: string | undefined, entries: SetEntries, run?: StudioSavedTrainKey,
) {
  return useQuery(setProjection(useQueryClient(), editor, step, set, entries, run));
}

function setProjection(
  queries: QueryClient, editor: ProjectEditController, step: string, set: string | undefined, entries: SetEntries,
  run?: StudioSavedTrainKey,
) {
  const { project_id: project, revision } = editor.getSnapshot().saved;
  const asked = JSON.stringify(entries);
  return {
    queryKey: setViewKey(project, revision, step, set ?? '', run, entries),
    ...stepRead(editor, revision, (signal) => call('readSetView',
      { revision, step, set: set!, entries, ...run && { run } }, { project, signal })),
    placeholderData: () => newestRead<StudioSetView>(queries, ['set-view', project],
      (key) => key[3] === step && key[4] === set && JSON.stringify(key[6]) === asked),
    enabled: set !== undefined,
  };
}

/** The selection's first run, whose uses of the Set in trials the view draws, on a step whose runs are selected. */
const trialRun = ({ step, sets }: Pick<SetViewModel, 'step' | 'sets'>) => sets.trialRuns(step.id)?.run ?? undefined;

/** The read of the shown Set's first range of entries, which states the Set's entry count and column labels. */
function useSetProjection(model: Pick<SetViewModel, 'editor' | 'step' | 'shown' | 'sets'>) {
  return useSetProjectionOn(model.editor, model.step.id, model.shown.set, { first: 0, count: readRange }, trialRun(model));
}

/** The ranges of `readRange` that `indices`, positions in a list, fall in, by their first position's index. */
const rangesOf = (indices: readonly number[]) => [...new Set(indices.map((index) => Math.floor(index / readRange)))];

/** The reads of the ranges of entries that `indices`, positions in the Set, fall in, by range. */
function useSetRanges(model: SetViewModel, indices: readonly number[]) {
  const queries = useQueryClient();
  const ranges = rangesOf(indices);
  return useQueries({
    queries: ranges.map((range) => setProjection(queries, model.editor, model.step.id, model.shown.set,
      { first: range * readRange, count: readRange }, trialRun(model))),
  });
}

const valueText = (value: AuthoredExpressionValue | null | undefined) => value == null ? '' : String(value);

/** An expression held as its text, written by `write`, which answers with a refusal's reason. */
function expressionField(id: string, label: string, value: AuthoredExpressionValue | null | undefined,
  write: ((text: string) => Made) | undefined, reason?: string | null): FieldModel {
  return {
    ...rawField({ id, label, type: { kind: 'string' }, value: valueText(value), change: write && ((next) => write(String(next))) }),
    reason: reason ?? undefined,
  };
}

/** A change of a part of the Model, which the Model view opens on; a change of training has no such part. */
export type ModelChange = StudioSetChange & { readonly address: NonNullable<StudioSetChange['address']> };

const changeLetters: Readonly<Record<StudioSetChange['mark'], ChangeLetter>> = { added: 'A', changed: 'M', removed: 'D' };

/** The edits of the shown Set, on the step, with their refusals as reasons. */
function setEdits(model: SetViewModel) {
  const { sets, step, shown } = model;
  const made = (edited: Promise<SetEdited>): Made => edited.then((result) => result.kind === 'refused' ? result.reason : undefined);
  const entry = <K extends SetCommand['kind']>(name: string, kind: K, key: string, rest: EntryCommand<K>) =>
    made(sets.editSet(name, { kind, step: step.id, set: shown.set, entry: key, ...rest } as unknown as SetCommand));
  return {
    entry,
    addEntry: async (label: string): Promise<string | undefined> => {
      const result = await sets.editSet(studioAccessibleName('addEntry', label), { kind: 'add_set_entry', step: step.id, set: shown.set, label });
      if (result.kind === 'refused') return result.reason;
      if (result.kind === 'stored' && result.edit.entry) model.choose(result.edit.entry.entry);
      return undefined;
    },
    duplicate: async (key: string, label: string) => {
      const result = await sets.editSet(studioAccessibleName('duplicate', label),
        { kind: 'duplicate_set_entry', step: step.id, set: shown.set, entry: key });
      if (result.kind === 'stored' && result.edit.entry) model.choose(result.edit.entry.entry);
      return result.kind === 'refused' ? result.reason : undefined;
    },
    renameLabel: (label: string, name: string) => made(sets.editSet(studioAccessibleName('rename', label),
      { kind: 'rename_set_variable', step: step.id, set: shown.set, label, name })),
    variable: (key: string, label: string, value: string) =>
      entry(studioAccessibleName('setValue', label), 'set_entry_variable', key, { label, value }),
    use: (use: 'across_runs' | 'in_trials') => made(sets.editSet(studioName(use === 'across_runs' ? 'toSweep' : 'useSetInTrials'),
      { kind: 'apply_set', step: step.id, set: shown.set, use })),
  };
}

type Edits = ReturnType<typeof setEdits>;

/** The name of a sampling, as the header and the Steps name a use in trials. */
const samplingName = (sampling: NonNullable<SetUse['sampling']>) => studioName(sampling);

/** In trials, or In trials on some runs where only some of the step's runs use the Set so. */
const inTrialsName = (use: SetUse) => use.some_runs ? studioFormat('someRunsInTrials', {}) : studioName('inTrials');

/** A use's text: Across runs and its run count, or In trials and its sampling. */
function useText(project: Project, plan: PlanStepView | undefined, use: SetUse) {
  if (use.use === 'in_trials') return studioFormat('setUseSampling', { use: inTrialsName(use), sampling: samplingName(use.sampling ?? 'weighted') });
  const count = plan?.sweeps.find(({ id }) => id === use.axis)?.values.length;
  return count === undefined ? studioName('acrossRuns') : studioFormat('setUseRuns', { use: studioName('acrossRuns'), count });
}

/** The header: the Set's name, edited in place, and the step's use of it as a link to where that use is edited. */
function SetHeader({ model }: { model: SetViewModel }) {
  const { project, step, shown, sets, editor } = model;
  const [renaming, setRenaming] = useState(false);
  const [refusal, setRefusal] = useState<string>();
  const label = labelOf(project.documents, shown.set);
  const uses = stepSetUses(step).filter(({ set }) => set === shown.set);
  const edits = setEdits(model);
  const settle = (made: Made) => { void made.then(setRefusal); };
  const trials = stepKinds[step.kind].sets_in_trials;
  return <span className="flex min-w-0 items-center gap-2">
    <InlineEdit value={label} editing={renaming} onEditingChange={setRenaming} aria-label={studioAccessibleName('rename', label)}
      className="min-w-0 font-medium"
      onCommit={(next) => {
        if (!sets.applies) return false;
        void editor.memberCommand(studioAccessibleName('rename', label),
          { kind: 'rename', family: 'documents', member: shown.set, label: next }, editor.getSnapshot().saved)
          .then(() => setRefusal(undefined), (error: unknown) => setRefusal(error instanceof Error ? error.message : String(error)));
      }}>
      <Button variant="bare" size="content" disabled={!sets.applies} onClick={() => setRenaming(true)}>{label}</Button>
    </InlineEdit>
    {uses.map((use) => <Button key={`${use.axis}:${use.some_runs ?? false}`} variant="bare" size="content" className="text-shell-muted underline-offset-2 hover:underline"
      onClick={() => model.goToUse(use)}>{useText(project, step, use)} ↗</Button>)}
    {!uses.length && <>
      <span className="text-shell-muted">{studioFormat('notUsedByStep')}</span>
      <Button disabled={!sets.applies} onClick={() => settle(edits.use('across_runs'))}><StudioName id="toSweep" /></Button>
      {trials && <Button disabled={!sets.applies} onClick={() => settle(edits.use('in_trials'))}><StudioName id="useSetInTrials" /></Button>}
    </>}
    {refusal && <FieldProblem reason={refusal} />}
  </span>;
}

/** The labels the table has a column for: the entries' variables' labels in the order they first occur, then those added. */
function columnLabels(view: StudioSetView, added: readonly string[]) {
  return [...view.variable_labels, ...added.filter((label) => !view.variable_labels.includes(label))];
}

/** A row's height before it is measured, and the most member lines a family shows before the rest scroll. */
const rowEstimate = 28;
const shownMembers = 8;
const memberCell = '!h-auto !py-0 align-top';

/**
 * The entries table on the `drawn`-th Model: Name, Over, a column per variable label, then Alters, with a family's
 * members beneath it. It mounts the rows in view, and reads the ranges of entries they fall in.
 */
function SetTable({ model, view, drawn }: { model: SetViewModel; view: StudioSetView; drawn: number }) {
  const edits = setEdits(model);
  const { marks } = model;
  const [added, setAdded] = useState<readonly string[]>([]);
  const [adding, setAdding] = useState(false);
  const [addingColumn, setAddingColumn] = useState(false);
  const [opened, setOpened] = useState<ReadonlySet<string>>(new Set());
  const [renaming, setRenaming] = useState<string>();
  const [refusals, setRefusals] = useState<Readonly<Record<string, string | undefined>>>({});
  const scroll = useRef<HTMLDivElement>(null);
  const getScrollElement = useCallback(() => scroll.current, []);
  const virtual = useVirtualizer({
    count: view.count, getScrollElement, estimateSize: () => rowEstimate, overscan: 8,
    initialRect: { width: 0, height: 360 },
  });
  const items = virtual.getVirtualItems();
  const ranges = useSetRanges(model, items.map(({ index }) => index));
  const byOrdinal = new Map<number, StudioSetViewEntry>();
  for (const read of [{ data: view }, ...ranges]) {
    for (const entry of read.data?.models[drawn]?.entries ?? []) byOrdinal.set(entry.ordinal, entry);
  }
  const mounted = items.flatMap(({ index }) => byOrdinal.get(index) ?? []);
  const refuse = (key: string) => (reason: string | undefined) => setRefusals((current) => ({ ...current, [key]: reason }));
  const labels = columnLabels(view, added);
  const columns: TableColumn[] = [
    { least: '8rem', greatest: '18rem' }, { least: '4rem', greatest: '10rem' },
    ...[...labels, ...addingColumn ? [''] : []].map(() => ({ least: '6rem', greatest: '18rem' })), { least: '10rem', greatest: '32rem' },
  ];
  const width = columns.length + 1;
  const applies = model.sets.applies;
  const toggle = (key: string) => setOpened((current) => {
    const next = new Set(current);
    if (!next.delete(key)) next.add(key);
    return next;
  });
  const renameColumn = (label: string, name: string) => {
    if (!view.variable_labels.includes(label)) {
      setAdded((current) => current.map((each) => each === label ? name : each));
      return;
    }
    void edits.renameLabel(label, name).then(refuse(`column:${label}`));
  };
  const top = items[0]?.start ?? 0;
  const bottom = items.length ? virtual.getTotalSize() - items[items.length - 1]!.end : 0;
  return <Table aria-label={studioAccessibleName('set', view.label)} aria-rowcount={view.count + 1} columns={columns} held={1}
    box={{ ref: scroll, axis: 'both', className: 'min-h-0 flex-1' }}
    addRow={applies ? { ...studioLabel('addEntry'), onAdd: () => setAdding(true), disabled: adding } : undefined}
    addColumn={applies ? { ...studioLabel('addVariable'), onAdd: () => setAddingColumn(true), disabled: addingColumn } : undefined}
    moveRow={applies ? (key, index) => edits.entry(studioAccessibleName('move', key), 'move_set_entry', key,
      { index: mounted[index]?.ordinal ?? index }).then(refuse(key)) : undefined}>
    <thead className="sticky top-0 z-10"><TableHeaderRow>
      <TableHeaderCell scope="col"><StudioName id="name" /></TableHeaderCell>
      <TableHeaderCell scope="col"><StudioName id="over" /></TableHeaderCell>
      {labels.map((label) => <TableHeaderCell key={label} scope="col" className="font-mono">
        <span className="flex min-w-0 items-center">
          <InlineEdit form="cell" value={label} editing={renaming === `column:${label}`}
            onEditingChange={(editing) => setRenaming(editing ? `column:${label}` : undefined)}
            aria-label={studioAccessibleName('rename', label)} className="min-w-0 flex-1"
            onCommit={(name) => { if (applies) renameColumn(label, name); else return false; }} />
          {refusals[`column:${label}`] && <FieldProblem reason={refusals[`column:${label}`]!} />}
        </span>
      </TableHeaderCell>)}
      {addingColumn && <TableHeaderCell scope="col">
        <InlineEdit form="cell" value="" editing aria-label={studioName('addVariable')} className="min-w-0 font-mono"
          onEditingChange={(editing) => { if (!editing) setAddingColumn(false); }}
          onCommit={(name) => {
            if (labels.includes(name)) return false;
            setAdded((current) => [...current, name]);
            setAddingColumn(false);
          }} />
      </TableHeaderCell>}
      <TableHeaderCell scope="col"><StudioName id="alters" /></TableHeaderCell>
      <TableAddColumn />
    </TableHeaderRow></thead>
    {top > 0 && <tbody aria-hidden="true"><tr><td colSpan={width} style={{ height: top }} /></tr></tbody>}
    {items.map(({ index, key }) => {
      const entry = byOrdinal.get(index);
      if (!entry) return <tbody key={key} data-index={index} ref={virtual.measureElement}>
        <TableRow aria-rowindex={index + 2}><TableCell colSpan={width} /></TableRow>
      </tbody>;
      const open = opened.has(entry.key);
      const chosen = marks.scope?.entry === entry.key;
      return <tbody key={key} data-index={index} ref={virtual.measureElement}>
        <EntryRow entry={entry} count={view.count} labels={labels} adding={addingColumn}
          open={open} toggle={() => toggle(entry.key)} chosen={chosen}
          related={!chosen && marks.entries.has(entry.key)} model={model} edits={edits}
          renaming={renaming === entry.key} setRenaming={(editing) => setRenaming(editing ? entry.key : undefined)}
          refusal={refusals[entry.key]} refuse={refuse(entry.key)} />
        {open && !!entry.member_count && <MemberRows model={model} entry={entry} labels={labels} adding={addingColumn}
          marked={chosen ? marks.scope?.member : undefined} choose={(member) => model.choose(entry.key, member)} />}
      </tbody>;
    })}
    {bottom > 0 && <tbody aria-hidden="true"><tr><td colSpan={width} style={{ height: bottom }} /></tr></tbody>}
    {adding && <tbody><NewEntry add={edits.addEntry} done={() => setAdding(false)} cells={labels.length + (addingColumn ? 1 : 0) + 2} /></tbody>}
  </Table>;
}

/** The reads of the ranges of family `entry`'s members that `indices`, positions in the family, fall in, by range. */
function useSetMemberRanges(model: SetViewModel, entry: string, indices: readonly number[]) {
  const { project_id: project, revision } = model.editor.getSnapshot().saved;
  return useQueries({
    queries: rangesOf(indices).map((range) => ({
      queryKey: ['set-members', project, revision, model.shown.set, entry, range] as const,
      ...stepRead(model.editor, revision, (signal) => call('readSetMembers',
        { revision, set: model.shown.set, entry, members: { first: range * readRange, count: readRange } }, { project, signal })),
    })),
  });
}

/**
 * A family's members, beneath it, muted and read only: each column's lines scroll together inside a fixed height, so a
 * family of hundreds takes the room of a few. It mounts the lines in view and reads the ranges of members they fall
 * in. Choosing a member selects the family, with the member marked.
 */
export function MemberRows({ model, entry, labels, adding, marked, choose }: {
  model: SetViewModel; entry: StudioSetViewEntry; labels: readonly string[]; adding: boolean; marked?: string;
  choose(member: string): void;
}) {
  const row = useRef<HTMLTableRowElement>(null);
  const bar = useRef<HTMLDivElement>(null);
  const getScrollElement = useCallback(() => bar.current, []);
  const count = entry.member_count ?? 0;
  const virtual = useVirtualizer({
    count, getScrollElement, estimateSize: () => rowEstimate, overscan: 8,
    initialRect: { width: 0, height: shownMembers * rowEstimate },
  });
  const items = virtual.getVirtualItems();
  const reads = useSetMemberRanges(model, entry.key, items.map(({ index }) => index));
  const byOrdinal = new Map<number, StudioSetPlacedMember>();
  for (const read of reads) for (const member of read.data?.members ?? []) byOrdinal.set(member.ordinal, member);
  const top = items[0]?.start ?? 0;
  const bottom = items.length ? virtual.getTotalSize() - items[items.length - 1]!.end : 0;
  const follow = (from: HTMLElement) => {
    for (const box of row.current?.querySelectorAll<HTMLElement>('[data-member-scroll]') ?? []) {
      if (box !== from && box.scrollTop !== from.scrollTop) box.scrollTop = from.scrollTop;
    }
  };
  const lines = (line: (member: StudioSetPlacedMember) => ReactNode,
    { bar: scrolls = false, measured = false, className }: { bar?: boolean; measured?: boolean; className?: string } = {}) =>
    <div data-member-scroll="" ref={scrolls ? bar : undefined} onScroll={(event) => follow(event.currentTarget)}
      style={{ height: `calc(var(--row-height) * ${Math.min(shownMembers, count)})` }}
      className={clsx('overflow-y-auto', !scrolls && '[scrollbar-width:none]')}>
      {top > 0 && <div aria-hidden="true" style={{ height: top }} />}
      {items.map(({ index }) => {
        const member = byOrdinal.get(index);
        return <div key={index} data-index={index} ref={measured ? virtual.measureElement : undefined}
          aria-current={member && member.key === marked || undefined}
          className={clsx('flex h-row min-w-0 items-center truncate aria-[current]:bg-shell-row-selected', className)}
          onPointerDown={member && (() => choose(member.key))}>{member && line(member)}</div>;
      })}
      {bottom > 0 && <div aria-hidden="true" style={{ height: bottom }} />}
    </div>;
  return <TableRow ref={row} className="text-shell-muted">
    <TableRowHeader className={memberCell} aria-label={studioAccessibleName('members', entry.label)}>
      {lines((member) => <span className="truncate">{member.label}</span>, { className: 'pl-5', measured: true })}
    </TableRowHeader>
    <TableCell className={memberCell}>{lines((member) => Object.values(member.indices).join(', '))}</TableCell>
    {labels.map((label) => <TableCell key={label} className={clsx(memberCell, 'font-mono')}>
      {lines((member) => valueText(member.variables.find((variable) => variable.label === label)?.value))}
    </TableCell>)}
    {adding && <TableCell className={memberCell} />}
    <TableCell className={memberCell}>{lines(() => null, { bar: true })}</TableCell>
  </TableRow>;
}

/** An entry's row: its name with a family's count and disclosure, its indices, its variables' cells and its changes. */
function EntryRow({ entry, count, labels, adding, open, toggle, chosen, related, model, edits, renaming, setRenaming, refusal, refuse }: {
  entry: StudioSetViewEntry; count: number; labels: readonly string[]; adding: boolean;
  open: boolean; toggle(): void; chosen: boolean; related: boolean; model: SetViewModel; edits: Edits;
  renaming: boolean; setRenaming(editing: boolean): void; refusal?: string; refuse(reason: string | undefined): void;
}) {
  const applies = model.sets.applies;
  const settle = (made: Made) => { void made.then(refuse); };
  const family = entry.over && entry.over.length > 0;
  const Disclosure = open ? ChevronDown : ChevronRight;
  const problem = refusal ?? (entry.problems?.length ? entry.problems.join(' ') : undefined);
  const over = (entry.over ?? []).map(({ name }) => name).join(', ') + (entry.combination === 'zip' ? ` · ${studioName('zip')}` : '');
  const index = entry.ordinal;
  return <TableRow aria-rowindex={index + 2} selected={chosen} related={related}
    onPointerDown={() => { if (!chosen) model.choose(entry.key); }}
    sortable={applies ? { id: entry.key, label: studioAccessibleName('move', entry.label) } : undefined}
    menu={applies ? { label: studioAccessibleName('entry', entry.label), items: <>
      <MenuItem onClick={() => setRenaming(true)}><StudioName id="rename" /></MenuItem>
      <MenuItem onClick={() => settle(edits.duplicate(entry.key, entry.label))}><StudioName id="duplicate" /></MenuItem>
      <MenuItem disabled={index === 0} onClick={() => settle(edits.entry(studioAccessibleName('moveEarlier', entry.label), 'move_set_entry', entry.key, { index: index - 1 }))}>
        <StudioName id="moveEarlier" />
      </MenuItem>
      <MenuItem disabled={index === count - 1} onClick={() => settle(edits.entry(studioAccessibleName('moveLater', entry.label), 'move_set_entry', entry.key, { index: index + 1 }))}>
        <StudioName id="moveLater" />
      </MenuItem>
      <MenuItem onClick={() => settle(edits.entry(studioAccessibleName('remove', entry.label), 'remove_set_entry', entry.key, {}).then((reason) => {
        if (!reason && chosen) model.choose(null);
        return reason;
      }))}><StudioName id="remove" /></MenuItem>
    </> } : undefined}>
    <TableFieldCell header>
      <span className="flex h-full min-w-0 items-center">
        {family ? <IconButton variant="ghost" size="mark" label={studioAccessibleName('members', entry.label)} pressed={open}
          icon={<Disclosure aria-hidden="true" />} onClick={toggle} /> : <span className="w-5 shrink-0" />}
        <InlineEdit form="cell" value={entry.label} editing={renaming} onEditingChange={setRenaming}
          aria-label={studioAccessibleName('rename', entry.label)} className="min-w-0 flex-1"
          onCommit={(label) => {
            if (!applies) return false;
            settle(edits.entry(studioAccessibleName('rename', entry.label), 'rename_set_entry', entry.key, { label }));
          }} />
        <FamilyCount count={entry.member_count} />
        {problem && <FieldProblem reason={problem} />}
      </span>
    </TableFieldCell>
    <TableCell className="text-shell-muted">{over}</TableCell>
    {labels.map((label) => {
      const variable = entry.variables?.find(({ variable: stored }) => stored.label === label);
      return <TableFieldCell key={label}>
        <ValueField form="cell" model={expressionField(`${entry.key}:${label}`, studioAccessibleName('setValue', `${entry.label} ${label}`),
          variable?.variable.value, applies ? (value) => edits.variable(entry.key, label, value) : undefined, variable?.problem)} />
      </TableFieldCell>;
    })}
    {adding && <TableCell />}
    <TableCell><Alters entry={entry} open={model.openChange && ((change) => model.openChange!(entry.key, change))} /></TableCell>
  </TableRow>;
}

/**
 * A change's mark, its name as the Model view names it, and `between runs` where it applies only there. Measured, its
 * Problem takes the room of its mark without stating it.
 */
function AlterName({ change, measured = false }: { change: StudioSetChange; measured?: boolean }) {
  return <>
    <ChangeMark letter={changeLetters[change.mark]} tip={studioName(change.mark)} />
    <span className="truncate">{change.name}</span>
    {change.value != null && <span className="shrink-0 text-shell-muted">{change.value}</span>}
    {change.between_runs && <span className="shrink-0 text-shell-muted"><StudioName id="betweenRuns" /></span>}
    {change.problem && (measured ? <span className="inline-flex size-[1.5em] shrink-0" /> : <FieldProblem reason={change.problem} />)}
  </>;
}

/** One change of an entry, which opens the Model view on the part it changes. */
function AlterItem({ change, open }: { change: StudioSetChange; open?: (change: ModelChange) => void }) {
  const { address } = change;
  return <li className="flex min-w-0 items-center gap-1">
    {open && address ? <Button variant="bare" size="content" className="flex min-w-0 items-center gap-1" onClick={() => open({ ...change, address })}>
      <AlterName change={change} />
    </Button> : <AlterName change={change} />}
  </li>;
}

/** How many items of `widths` fit in `available` beside a count of the rest `count` wide; the first always shows. */
function fittingItems(available: number, gap: number, widths: readonly number[], count: number) {
  let used = 0;
  for (let index = 0; index < widths.length; index++) {
    used += (index ? gap : 0) + widths[index]!;
    const rest = index < widths.length - 1 ? gap + count : 0;
    if (used + rest > available) return Math.max(1, index);
  }
  return widths.length;
}

/**
 * Every change the entry makes to the Model, on one line: the changes that fit, and a count of the rest whose tip
 * lists them. The first change always shows, cut short where it alone does not fit.
 */
function Alters({ entry, open }: { entry: StudioSetViewEntry; open?: (change: ModelChange) => void }) {
  const changes = entry.changes ?? [];
  const line = useRef<HTMLUListElement>(null);
  const ruler = useRef<HTMLDivElement>(null);
  const [fitting, setFitting] = useState(changes.length);
  const signature = changes.map(({ name, value, mark, between_runs, problem }) => [name, value, mark, between_runs, problem].join('\u0000')).join('\u0001');
  useLayoutEffect(() => {
    const node = line.current;
    const measure = ruler.current;
    if (!node || !measure) return;
    const update = () => {
      const widths = [...measure.querySelectorAll<HTMLElement>(':scope > [data-measure="change"]')].map((item) => item.offsetWidth);
      const count = measure.querySelector<HTMLElement>(':scope > [data-measure="count"]')?.offsetWidth ?? 0;
      setFitting(fittingItems(node.clientWidth, parseFloat(getComputedStyle(measure).columnGap) || 0, widths, count));
    };
    const sizes = new ResizeObserver(update);
    sizes.observe(node);
    sizes.observe(measure);
    update();
    return () => sizes.disconnect();
  }, [signature]);
  const rest = changes.slice(fitting);
  return <div className="relative h-full min-w-0">
    <div ref={ruler} aria-hidden="true" className="pointer-events-none invisible absolute start-0 top-0 flex w-max items-center gap-x-3">
      {changes.map((change, index) => <span key={index} data-measure="change" className="flex items-center gap-1">
        <AlterName change={change} measured />
      </span>)}
      <span data-measure="count">{studioFormat('moreItems', { count: changes.length })}</span>
    </div>
    <ul ref={line} aria-label={studioAccessibleName('alters', entry.label)} className="flex h-full min-w-0 items-center gap-x-3 overflow-hidden">
      {changes.slice(0, fitting).map((change, index) => <AlterItem key={index} change={change} open={open} />)}
      {rest.length > 0 && <li className="shrink-0 text-shell-muted" {...appTip(studioAccessibleName('alters', changes.map(({ name }) => name).join(', ')))}>
        {studioFormat('moreItems', { count: rest.length })}
      </li>}
    </ul>
  </div>;
}

/** An entry being added: its name, which writes a plain entry when it is given. */
function NewEntry({ add, done, cells }: { add(label: string): Promise<string | undefined>; done(): void; cells: number }) {
  const [refusal, setRefusal] = useState<string>();
  return <TableRow>
    <TableFieldCell header>
      <span className="flex h-full min-w-0 items-center pl-5">
        <InlineEdit form="cell" value="" editing className="min-w-0 flex-1" aria-label={studioName('addEntry')}
          onEditingChange={(editing) => { if (!editing && !refusal) done(); }}
          onCommit={(label) => { void add(label).then((reason) => { setRefusal(reason); if (!reason) done(); }); }} />
        {refusal && <FieldProblem reason={refusal} />}
      </span>
    </TableFieldCell>
    {Array.from({ length: cells }, (_, index) => <TableCell key={index} />)}
  </TableRow>;
}

/** The Set view's body: the entries table of the shown Set on each Model the step's runs read, named when they are several. */
function SetBody({ model }: { model: SetViewModel }) {
  const read = useSetProjection(model);
  const view = read.data;
  return <StudioRegion state={studioReadState('set', view, read.error, () => { void read.refetch(); })}>
    {view && <div className="flex h-full min-h-0 flex-col gap-2">
      {view.models.map((drawn, index) => <section key={drawn.label ?? index} className="flex min-h-0 flex-1 flex-col gap-1">
        {drawn.label != null && <h2 className="font-medium">{drawn.label}</h2>}
        <SetTable model={model} view={view} drawn={index} />
      </section>)}
    </div>}
  </StudioRegion>;
}

/** The drawer: the Sets the step uses, each with its use, then the others; New Set, Duplicate, Rename and Detach. */
function SetDrawer({ model, sections }: { model: SetViewModel; sections: DrawerSections }) {
  const { project, step, shown, sets, editor } = model;
  const { used, others } = projectSets(project, step);
  const uses = stepSetUses(step);
  const documents = project.documents ?? {};
  const member = (name: string, command: Parameters<ProjectEditController['memberCommand']>[1]) =>
    editor.memberCommand(name, command, editor.getSnapshot().saved);
  const node = (set: string, usedHere: boolean): TreeNode => {
    const steps = setSteps(model.steps, set).length;
    const holds = usedHere && set === shown.set && model.marks.entries.size > 0;
    return {
      id: set, name: documents[set].label,
      detail: usedHere ? uses.filter((use) => use.set === set).map((use) => use.use === 'across_runs' ? studioName('acrossRuns') : inTrialsName(use)).join(', ')
        : steps > 1 ? String(steps) : undefined,
      trailing: holds ? <span aria-hidden="true" className="size-1.5 rounded-full bg-shell-accent" /> : undefined,
    };
  };
  const tree = (ids: readonly string[], usedHere: boolean) => <Tree aria-label={studioName('sets')}
    nodes={ids.map((id) => node(id, usedHere))} selected={[shown.set]}
    onSelectedChange={(ids) => { const chosen = ids.at(-1); if (chosen && chosen !== shown.set) model.show({ set: chosen }); }}
    onRename={sets.applies ? (id, label) => { void member(studioAccessibleName('rename', documents[id].label), { kind: 'rename', family: 'documents', member: id, label }); } : undefined}
    menu={sets.applies ? (item) => <>
      <MenuItem onClick={() => {
        void member(studioAccessibleName('duplicate', documents[item.id].label), { kind: 'duplicate', family: 'documents', member: item.id })
          .then(({ member: copy }) => { if (copy) model.show({ set: copy }); });
      }}><StudioName id="duplicate" /></MenuItem>
      {'base' in documents[item.id] && <MenuItem onClick={() => {
        void member(studioAccessibleName('detach', documents[item.id].label), { kind: 'detach', member: item.id });
      }}><StudioName id="detach" /></MenuItem>}
    </> : undefined} />;
  return <Drawer sections={sections}>
    <DrawerSection sections={sections} id="set.sets" name={studioName('sets')} help="sets"
      actions={sets.applies && <IconButton variant="ghost" size="mark" {...studioLabel('newSet')} icon={<Plus aria-hidden="true" />}
        onClick={() => sets.newSet(step.id, undefined, (set) => model.show({ set }))} />}>
      {used.length > 0 && tree(used, true)}
      {used.length > 0 && others.length > 0 && <hr className="border-shell-divider" />}
      {others.length > 0 && tree(others, false)}
    </DrawerSection>
  </Drawer>;
}

/** The Inspector with no entry selected: the Set's name, the steps that use it and how, and how many entries fit in trials. */
function SetInspector({ model }: { model: SetViewModel }) {
  const { project, shown } = model;
  const label = labelOf(project.documents, shown.set);
  const steps = setSteps(model.steps, shown.set);
  return <Inspector name={label} type={studioName('set')}>
    {steps.length > 0 && <FieldRow {...studioLabel('steps')}>
      <ul className="grid gap-0.5">
        {steps.flatMap((step) => stepSetUses(step).filter(({ set }) => set === shown.set).map((use) =>
          <li key={`${step.id}:${use.axis}:${use.some_runs ?? false}`}>
            <Button variant="bare" size="content" className="underline-offset-2 hover:underline" onClick={() => model.goToStep(step.id)}>
              {labelOf(project.steps, step.id)} · {use.use === 'in_trials'
                ? `${inTrialsName(use)}, ${samplingName(use.sampling ?? 'weighted')}` : studioName('acrossRuns')}
            </Button>
          </li>))}
      </ul>
    </FieldRow>}
    <TrialFit model={model} />
  </Inspector>;
}

/** How many of the Set's entries the step's trials can use, where some cannot; read while the Set's Inspector is shown. */
function TrialFit({ model }: { model: SetViewModel }) {
  const { editor, step, shown } = model;
  const { project_id: project, revision } = editor.getSnapshot().saved;
  const read = useQuery({
    queryKey: ['set-trial-fit', project, revision, step.id, shown.set] as const,
    ...stepRead(editor, revision, (signal) => call('readSetTrialFit', { revision, step: step.id, set: shown.set }, { project, signal })),
  });
  const fit = read.data;
  return <StudioRegion state={studioReadState('set', fit, read.error, () => { void read.refetch(); })}>
    {fit && fit.fitting < fit.entries && <span className="text-shell-muted">
      {studioFormat('placedEntries', { count: fit.fitting, total: fit.entries })}
    </span>}
  </StudioRegion>;
}

/** An index's name, edited in place, and its menu. */
function IndexName({ name, rename, items }: { name: string; rename?: (name: string) => void; items?: ReactNode }) {
  const [editing, setEditing] = useState(false);
  return <span className="flex min-w-0 items-center gap-1">
    <InlineEdit value={name} editing={editing} onEditingChange={setEditing} aria-label={studioAccessibleName('rename', name)}
      className="min-w-0 flex-1 font-mono" onCommit={(next) => { if (!rename) return false; rename(next); }}>
      <Button variant="bare" size="content" className="font-mono" disabled={!rename} onClick={() => setEditing(true)}>{name}</Button>
    </InlineEdit>
    {items && <Menu>
      <MenuTrigger render={<IconButton variant="ghost" size="mark" label={studioAccessibleName('remove', name)}
        icon={<MoreHorizontal aria-hidden="true" />} />} />
      <MenuContent aria-label={studioAccessibleName('remove', name)}>{items}</MenuContent>
    </Menu>}
  </span>;
}

/** A name typed into an add row: it writes when it is entered, or is refused there. */
function AddName({ name: id, subject, add }: { name: StudioNameId; subject?: string; add?: (name: string) => Made }) {
  const [editing, setEditing] = useState(false);
  const [refusal, setRefusal] = useState<string>();
  if (!add) return null;
  return <span className="flex min-w-0 items-center gap-1">
    {editing ? <InlineEdit value="" editing aria-label={studioAccessibleName(id, subject)} className="min-w-0 flex-1 font-mono"
      onEditingChange={setEditing}
      onCommit={(name) => { void add(name).then((reason) => { setRefusal(reason); if (!reason) setEditing(false); }); }} />
      : <IconButton variant="ghost" size="mark" label={studioAccessibleName(id, subject)} icon={<Plus aria-hidden="true" />} onClick={() => setEditing(true)} />}
    {refusal && <FieldProblem reason={refusal} />}
  </span>;
}

/**
 * The Inspector for an entry: its name, its member names where it is a family, its Over with each index's rule or
 * named values, and its variables. An index added by name and not yet given a rule or a value is held here until it
 * is, as Frame 10 draws it.
 */
function EntryInspector({ model, drawn }: { model: SetViewModel; drawn: ReturnType<typeof entryOnModels> }) {
  const [{ entry }] = drawn;
  const problems = problemsByModel(drawn);
  const edits = setEdits(model);
  const applies = model.sets.applies;
  const [pending, setPending] = useState<readonly string[]>([]);
  const [refusal, setRefusal] = useState<string>();
  const [renaming, setRenaming] = useState(false);
  const write = <K extends SetCommand['kind']>(name: string, kind: K, rest: EntryCommand<K>): Made =>
    edits.entry(name, kind, entry.key, rest);
  const settle = (made: Made) => { void made.then(setRefusal); };
  const stored = entry.over ?? [];
  const indices = [
    ...stored.map((index) => ({ index, pending: false })),
    ...pending.filter((name) => !stored.some((index) => index.name === name)).map((name) => ({ index: { name, values: [] }, pending: true })),
  ];
  const family = stored.length > 0;
  const placeholder = '0';
  return <Inspector name={<InlineEdit value={entry.label} editing={renaming} onEditingChange={setRenaming}
    aria-label={studioAccessibleName('rename', entry.label)} className="min-w-0"
    onCommit={(label) => { if (!applies) return false; settle(write(studioAccessibleName('rename', entry.label), 'rename_set_entry', { label })); }}>
    <Button variant="bare" size="content" disabled={!applies} onClick={() => setRenaming(true)}>{entry.label}</Button>
  </InlineEdit>}
  type={<span className="flex items-center gap-1"><StudioName id="entry" /><FamilyCount count={entry.member_count} /></span>}>
    {refusal && <p role="alert">{refusal}</p>}
    {problems.every.map((problem) => <p key={problem} role="alert">{problem}</p>)}
    {problems.models.map(({ label, problems }) => <section key={label} className="space-y-1">
      <h2 className="font-medium">{label}</h2>
      {problems.map((problem) => <p key={problem} role="alert">{problem}</p>)}
    </section>)}
    {family && <ValueField model={{
      ...rawField({ id: `${entry.key}:member-names`, ...studioLabel('memberNames'), type: { kind: 'string' }, value: entry.member_names ?? '',
        change: applies ? (template) => write(studioName('memberNames'), 'set_entry_member_names',
          { template: String(template).trim() || null }) : undefined }),
    }} />}
    <Section level="group" name={studioName('over')} help="over" bodyClassName="grid gap-1">
      {indices.map(({ index, pending: held }) => {
        const remove = held ? () => setPending((current) => current.filter((name) => name !== index.name))
          : () => settle(write(studioAccessibleName('remove', index.name), 'remove_set_entry_index', { index: index.name }));
        const named = index.values ?? [];
        const ruled = !held && named.length === 0;
        return <div key={index.name} className="grid gap-1">
          <IndexName name={index.name}
            rename={applies ? (name) => {
              if (held) setPending((current) => current.map((each) => each === index.name ? name : each));
              else settle(write(studioAccessibleName('rename', index.name), 'rename_set_entry_index', { index: index.name, name }));
            } : undefined}
            items={applies && <MenuItem onClick={remove}><StudioName id="remove" /></MenuItem>} />
          {(held || ruled) && <ValueField form="cell" model={expressionField(`${entry.key}:over:${index.name}`, index.name,
            'rule' in index ? index.rule : undefined,
            applies ? (rule) => write(studioAccessibleName('set', index.name), 'set_entry_index', { index: index.name, rule })
              .then((reason) => { if (!reason) setPending((current) => current.filter((name) => name !== index.name)); return reason; })
              : undefined,
            'problem' in index ? index.problem : undefined)} />}
          {named.map((value) => <div key={value.key} className="grid grid-cols-[minmax(3rem,auto)_1fr] items-center gap-1 pl-3">
            <IndexName name={value.label}
              rename={applies ? (label) => settle(write(studioAccessibleName('rename', value.label), 'rename_index_value',
                { index: index.name, value_key: value.key, label })) : undefined}
              items={applies && <MenuItem onClick={() => settle(write(studioAccessibleName('remove', value.label), 'remove_index_value',
                { index: index.name, value_key: value.key }))}><StudioName id="remove" /></MenuItem>} />
            <ValueField form="cell" model={expressionField(`${entry.key}:over:${index.name}:${value.key}`, value.label, value.value,
              applies ? (text) => write(studioAccessibleName('set', value.label), 'set_index_value',
                { index: index.name, value_key: value.key, value: text }) : undefined)} />
          </div>)}
          {(held || !ruled) && <span className="pl-3"><AddName name="addValue" subject={index.name}
            add={applies ? (label) => write(studioAccessibleName('addValue', label), 'add_index_value',
              { index: index.name, label, value: placeholder })
              .then((reason) => { if (!reason) setPending((current) => current.filter((name) => name !== index.name)); return reason; })
              : undefined} /></span>}
          {'problem' in index && index.problem && !ruled && <p role="alert">{index.problem}</p>}
        </div>;
      })}
      <AddName name="addIndex" add={applies ? async (name) => {
        if (indices.some((index) => index.index.name === name)) return studioReason('takesDistinct', studioName('over'));
        setPending((current) => [...current, name]);
        return undefined;
      } : undefined} />
      {stored.length > 1 && <label className="grid gap-1"><StudioName id="combination" />
        <Select aria-label={studioName('combination')} value={entry.combination ?? 'cross'} disabled={!applies}
          items={(['cross', 'zip'] as const).map((value) => ({ value, ...studioLabel(value) }))}
          onValueChange={(combination) => settle(write(studioName('combination'), 'set_entry_combination', { combination }))} />
      </label>}
    </Section>
    <Section level="group" name={studioName('variables')} help="variables" bodyClassName="grid gap-2">
      {(entry.variables ?? []).map(({ key, variable, problem }) => <div key={key} className="grid gap-1">
        <IndexName name={variable.label}
          items={applies && <MenuItem onClick={() => settle(write(studioAccessibleName('remove', variable.label), 'remove_set_entry_variable',
            { label: variable.label }))}><StudioName id="remove" /></MenuItem>} />
        <ValueField model={expressionField(`${entry.key}:variable:${key}`, studioName('value'), variable.value,
          applies ? (value) => edits.variable(entry.key, variable.label, value) : undefined, problem)} />
        <VariableTask model={model} entry={entry} variable={key} />
      </div>)}
      <AddName name="addVariable"
        add={applies ? (label) => edits.variable(entry.key, label, placeholder) : undefined} />
    </Section>
  </Inspector>;
}

/** A variable's Type, a choice of the catalogue's types, and on a trial step the Model values it initializes. */
function VariableTask({ model, entry, variable: key }: { model: SetViewModel; entry: StudioSetViewEntry; variable: string }) {
  const types = useAuthoringCatalog().data?.tasks.value_types ?? [];
  const variables: readonly StudioSetVariable[] = entry.variables ?? [];
  const { variable, initializes = [] } = variables.find((item) => item.key === key)!;
  const applies = model.sets.applies;
  /** Stores the entry's variables or links through the step, as the Task view does for an entry's variable. */
  const write = (name: string, change: { task_variables?: Record<string, StoredVariable>; task_links?: Record<string, string> }) =>
    model.sets.editSet(name, { kind: 'set_entry_task', step: model.step.id, set: model.shown.set, entry: entry.key, ...change })
      .then((result) => result.kind === 'refused' ? result.reason : undefined);
  const name = typeName(variable.type, types);
  const named = types.some(({ type }) => sameType(type, variable.type));
  const options = [...named ? [] : [{ value: name, label: name }], ...types.map(({ name }) => ({ value: name, label: name }))];
  const type = rawField({
    id: `${entry.key}:type:${key}`, ...studioLabel('type'), value: name, type: { kind: 'choice', options },
    change: applies ? (chosen) => {
      const next = types.find((item) => item.name === chosen)?.type;
      return next && write(studioAccessibleName('set', studioName('type')), {
        task_variables: Object.fromEntries(variables.map((item) => [item.key, item.key === key ? { ...item.variable, type: next } : item.variable])),
      });
    } : undefined,
  });
  const resets = model.resets;
  const starts = new Map(resets?.map((reset) => [reset.address_text, startOf(reset)]));
  const links = variables.flatMap((item) => (item.initializes ?? []).map((field) => [field, item.key] as const));
  return <>
    <ValueField model={type} />
    {resets && <FieldRow {...studioLabel('initializes')}><Initializes variable={variable.label} initializes={{
      anchor: `${entry.key}:initializes:${key}`,
      chosen: initializes.map((field) => starts.get(field) ?? { id: field, name: field, path: [field] }),
      options: resets.filter((reset) => fits(reset.type, variable.type)).map(startOf),
      toggle: applies ? (field) => write(studioAccessibleName('set', studioName('initializes')), {
        task_links: Object.fromEntries([
          ...links.filter(([linked]) => linked !== field),
          ...initializes.includes(field) ? [] : [[field, key] as const],
        ]),
      }) : undefined,
    }} /></FieldRow>}
  </>;
}

/** The Inspector: the selected entry's, or, with none selected, the Set's. */
function SetViewInspector({ model }: { model: SetViewModel }) {
  const scope = model.marks.scope;
  const read = useSetProjectionOn(model.editor, model.step.id, scope && model.shown.set, { keys: scope ? [scope.entry] : [] }, trialRun(model));
  const drawn = scope ? entryOnModels(read.data?.models ?? [], scope.entry) : [];
  return drawn.length > 0 ? <EntryInspector key={scope!.entry} model={model} drawn={drawn} /> : <SetInspector model={model} />;
}

/** The Set view of the step: its header, the entries table, the drawer's Sets and the Inspector. */
export function setViewRegion(model: SetViewModel, sections: DrawerSections): ProjectWindowViewRegion {
  return {
    header: <SetHeader model={model} />,
    body: <SetBody model={model} />,
    drawer: <SetDrawer model={model} sections={sections} />,
    inspector: <SetViewInspector model={model} />,
  };
}
