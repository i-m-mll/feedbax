import { appTip } from '@window-shell/browser/tooltip';
import { Activity } from 'lucide-react';
import clsx from 'clsx';
import { Fragment, useEffect, useState } from 'react';
import { studioAccessibleName, studioName, studioReason, studioValueType } from '@/components/activity/studioVocabulary';
import { FamilyCount } from '../FamilyOver';
import { ChangeMark } from '@/components/ui/ChangeMark';
import { FieldProblem } from '@/components/ui/FieldProblem';
import { InlineEdit } from '@/components/ui/InlineEdit';
import { Select } from '@/components/ui/Select';
import { MenuCheckboxItem, MenuItem } from '@/components/ui/Menu';
import {
  Table, TableCell, TableFieldCell, TableHeaderCell, TableHeaderRow, TableRow, TableRowHeader, type TableColumn,
} from '@/components/ui/Table';
import { TreeChoice } from '@/components/ui/TreeChoice';
import { primaryText } from '@/components/ui/styles';
import { changeTip, ValueField } from '@/components/values/ValueField';
import type { StudioCommand } from '@/features/projectWindow/studioCommands';
import { entryKey } from './taskModel';
import type {
  EntryName, TaskSelection, TaskSetVariable, TaskVariable, UnstartedValue, VariableInitializes, WeightEdit, WeightSide,
} from './taskModel';
import { StudioName, studioLabel, studioTip } from '@/help/StudioName';

/** A refusal of a variable's edit, or nothing once it is made. */
type Made = Promise<string | undefined> | void;

export interface VariableEdits {
  /** Adds a variable named `name` at the end. */
  add?(name: string): Made;
  rename?(id: string, name: string): Made;
  remove?(id: string): Made;
  /** Moves the variable to `index` among the variables. */
  move?(id: string, index: number): Made;
  /** Makes the variable a list, or a single value again. */
  list?(id: string, list: boolean): Made;
}

/** A variable's type, with a list's count beside it. */
export function variableType({ type, count }: Pick<TaskVariable, 'type' | 'count'>) {
  return count === undefined ? type : `${type} × ${count.text ?? ''}`;
}

/** The mark of a variable read every step, because it reads `time` or the model. */
export function LevelMark({ variable }: { variable: Pick<TaskVariable, 'level'> }) {
  if (variable.level !== 'step') return null;
  return <span role="img" aria-label={studioName('perStep')} {...studioTip('perStep')}
    className="inline-flex shrink-0 text-shell-muted [&_svg]:size-[1em]"><Activity aria-hidden="true" /></span>;
}

const columns: readonly TableColumn[] = [{ least: '5rem', greatest: '16rem' }, { least: '6rem' }, { least: '8rem' }];
const drawnColumn: TableColumn = { least: '5rem' };
const initializesColumn: TableColumn = { least: '8rem' };

/** The Model values a variable initializes, as a choice over the Model's tree of those its type fits. */
function Initializes({ variable, initializes }: { variable: string; initializes?: VariableInitializes }) {
  const [refusal, setRefusal] = useState<string>();
  if (!initializes) return null;
  const { anchor, chosen, options, reason, changed, toggle } = initializes;
  const items = [...options, ...chosen.filter(({ id }) => !options.some((option) => option.id === id))];
  const shown = refusal ?? reason;
  return <div data-field={anchor} className="contents"><TreeChoice className="w-full" aria-label={studioAccessibleName('initializes', variable)}
    options={items.map(({ id, path }) => ({ value: id, path }))}
    checked={chosen.map(({ id }) => id)} text={chosen.map(({ name }) => name).join(', ')}
    disabled={!toggle} invalid={!!shown}
    trailing={(shown || changed) && <>
      {shown && <FieldProblem reason={shown} />}
      {changed && <ChangeMark tip={changeTip(changed.from)} reset={changed.reset && (() => { void changed.reset!(); })} />}
    </>}
    onToggle={(id) => {
      void Promise.resolve(toggle?.(id)).then((made) => setRefusal(made || undefined));
    }} /></div>;
}

/**
 * Variables as a table of Name, Type and Value. A name is edited by clicking into it; a variable is added at the foot
 * of the Name column once it has a name, removed by its row's menu, and moved by dragging its handle.
 */
export function TaskVariables({ variables, sets = [], unstarted = [], selected, select, edits, drawn }: {
  variables: readonly TaskVariable[];
  /** The Sets the step's trials apply, each a row after the variables with Use Across Runs in its menu. */
  sets?: readonly (TaskSetVariable & { readonly toSweep?: StudioCommand })[];
  /** The paired Model's values no variable initializes that the Task has a problem with, each a row after the Sets. */
  unstarted?: readonly UnstartedValue[];
  selected?: TaskSelection;
  select(selection: TaskSelection): void;
  edits: VariableEdits;
  /** Each variable's value in the trial the clock shows, by id, drawn in a column before Initializes. */
  drawn?: Readonly<Record<string, string>>;
}) {
  const [renaming, setRenaming] = useState<string>();
  const [adding, setAdding] = useState(false);
  const [refusals, setRefusals] = useState<Readonly<Record<string, string>>>({});
  const refuse = (id: string) => (reason: string | undefined) =>
    setRefusals((current) => ({ ...current, [id]: reason ?? '' }));
  const settle = (id: string, made: Made) => { void Promise.resolve(made).then((reason) => refuse(id)(reason || undefined)); };
  const move = edits.move && ((id: string, index: number) => {
    const made = edits.move!(id, index);
    settle(id, made);
    return made;
  });
  const own = variables.filter(({ entry }) => !entry);
  const groups = new Map<string, { entry: EntryName; variables: TaskVariable[] }>();
  for (const variable of variables) {
    if (variable.entry) (groups.get(variable.entry.key) ?? groups.set(variable.entry.key, { entry: variable.entry, variables: [] })
      .get(variable.entry.key)!).variables.push(variable);
  }
  const row = (variable: TaskVariable) => ({
    variable, drawn, edits, settle, refusal: refusals[variable.id],
    chosen: selected?.kind === 'variable' && selected.id === variable.id,
    choose: () => select({ kind: 'variable', id: variable.id }),
    renaming: renaming === variable.id, setRenaming: (editing: boolean) => setRenaming(editing ? variable.id : undefined),
  });
  return <Table aria-label={studioName('variables')} columns={[...columns, ...drawn ? [drawnColumn] : [], initializesColumn]} held={1}
    addRow={edits.add && { ...studioLabel('addVariable'), onAdd: () => setAdding(true), disabled: adding }}
    moveRow={move}>
    <thead><TableHeaderRow>
      <TableHeaderCell scope="col"><StudioName id="name" /></TableHeaderCell>
      <TableHeaderCell scope="col"><StudioName id="type" /></TableHeaderCell>
      <TableHeaderCell scope="col"><StudioName id="value" /></TableHeaderCell>
      {drawn && <TableHeaderCell scope="col"><StudioName id="drawn" /></TableHeaderCell>}
      <TableHeaderCell scope="col"><StudioName id="initializes" /></TableHeaderCell>
    </TableHeaderRow></thead>
    <tbody>{own.map((variable, index) => <VariableRow key={variable.id} {...row(variable)}
      order={move && { index, count: own.length, move }} />)}
    {[...groups.values()].map(({ entry, variables: added }) => {
      const chosen = selected?.kind === 'entry' && selected.id === entry.key;
      return <Fragment key={entry.key}>
        <TableRow selected={chosen} onPointerDown={() => { if (!chosen) select({ kind: 'entry', id: entry.key }); }}>
          <TableRowHeader>
            <span className="flex min-w-0 items-center gap-1"><span className="truncate">{entry.label}</span><FamilyCount count={entry.members} /></span>
          </TableRowHeader>
          <TableCell /><TableCell />{drawn && <TableCell />}<TableCell />
        </TableRow>
        {added.map((variable) => <VariableRow key={variable.id} {...row(variable)} grouped />)}
      </Fragment>;
    })}
    {sets.map((set) => <SetRow key={set.axis} set={set} drawn={!!drawn}
      selected={selected?.kind === 'entry' ? selected.id : undefined} />)}
    {unstarted.map((value) => <UnstartedRow key={value.id} value={value} drawn={!!drawn} />)}
    {adding && edits.add && <NewVariable add={edits.add} done={() => setAdding(false)} drawn={!!drawn} />}
    </tbody>
  </Table>;
}

/**
 * A variable's row: its name, edited by clicking into it, then its Type, Value, drawn value and Initializes. A
 * variable of the Task is moved by `order`; one a Set entry adds is drawn `grouped`, inset under its entry's row.
 */
function VariableRow({ variable, chosen, choose, renaming, setRenaming, refusal, edits, settle, drawn, order, grouped }: {
  variable: TaskVariable; chosen: boolean; choose(): void; renaming: boolean; setRenaming(editing: boolean): void;
  refusal?: string; edits: VariableEdits; settle(id: string, made: Made): void; drawn?: Readonly<Record<string, string>>;
  order?: { index: number; count: number; move(id: string, index: number): Made }; grouped?: boolean;
}) {
  const pick = () => { if (!chosen) choose(); };
  const { index = 0, count = 0, move } = order ?? {};
  return <TableRow selected={chosen} onPointerDown={pick} onFocusCapture={pick}
    sortable={move && { id: variable.id, label: studioAccessibleName('move', variable.name) }}
    menu={edits.remove && { label: studioAccessibleName('variable', variable.name), items: <>
      <MenuItem onClick={() => setRenaming(true)}><StudioName id="rename" /></MenuItem>
      {!grouped && <>
        <MenuItem disabled={index === 0 || !move} onClick={() => move?.(variable.id, index - 1)}><StudioName id="moveEarlier" /></MenuItem>
        <MenuItem disabled={index === count - 1 || !move} onClick={() => move?.(variable.id, index + 1)}><StudioName id="moveLater" /></MenuItem>
      </>}
      <MenuCheckboxItem checked={!!variable.count} disabled={!edits.list} closes
        onCheckedChange={(list) => settle(variable.id, edits.list?.(variable.id, list))}><StudioName id="listVariable" /></MenuCheckboxItem>
      <MenuItem onClick={() => settle(variable.id, edits.remove?.(variable.id))}><StudioName id="remove" /></MenuItem>
    </> }}>
    <TableFieldCell header>
      <span className={clsx('flex h-full min-w-0 items-center', grouped && 'pl-3')}>
        <InlineEdit form="cell" value={variable.name} editing={renaming}
          className="min-w-0 flex-1 font-mono" aria-label={studioAccessibleName('rename', variable.name)}
          onEditingChange={setRenaming}
          onCommit={(name) => { if (edits.rename) settle(variable.id, edits.rename(variable.id, name)); }} />
        {refusal && <FieldProblem reason={refusal} />}
        <LevelMark variable={variable} />
      </span>
    </TableFieldCell>
    <TableFieldCell {...appTip(studioValueType(variable.valueType))}>
      {variable.count ? <span className="flex min-w-0 items-center gap-1">
        <span className="min-w-0 flex-1"><ValueField form="cell" model={variable.typeChoice} /></span>
        <span aria-hidden="true" className="text-shell-muted">×</span>
        <span className="w-12 shrink-0"><ValueField form="cell" model={variable.count} /></span>
      </span> : <ValueField form="cell" model={variable.typeChoice} />}
    </TableFieldCell>
    <TableFieldCell><ValueField form="cell" model={variable.value} /></TableFieldCell>
    {drawn && <TableCell className="font-mono tabular-nums text-shell-muted">{drawn[variable.id]}</TableCell>}
    <TableFieldCell><Initializes variable={variable.name} initializes={variable.initializes} /></TableFieldCell>
  </TableRow>;
}

/**
 * A Set the trials apply, named as its sweep's label names it, with its entries and their weights in parts on the row's
 * one line, scrolling within their cell where they are wider than it, and on the row beneath it the condition a trial
 * meets to receive one.
 */
function SetRow({ set, drawn, selected }: {
  set: TaskSetVariable & { readonly toSweep?: StudioCommand }; drawn: boolean;
  /** The selected entry, as `entryKey` writes it. */
  selected?: string;
}) {
  const { toSweep, weigh } = set;
  return <>
  <TableRow menu={toSweep && { label: studioAccessibleName('variable', set.name), items:
    <MenuItem disabled={!toSweep.enabled} onClick={() => toSweep.run()}>{toSweep.title}</MenuItem> }}>
    <TableRowHeader className="font-mono">{set.name}</TableRowHeader>
    <TableCell className="text-shell-muted"><StudioName id="set" /></TableCell>
    <TableCell>
      <ul aria-label={studioAccessibleName('values', set.name)} className="flex h-full min-w-0 items-center gap-x-3 overflow-x-auto">
        {set.entries.map(({ id, label, weight, members }) => {
          const part = (side?: WeightSide) => weigh && ((value: number) => weigh(id, side, value));
          return <li key={id ?? ''} aria-current={id !== null && selected === entryKey(set.axis, id) || undefined}
            className="flex h-full shrink-0 items-center gap-1 rounded-sm px-1 aria-[current]:bg-shell-row-selected">
            <span>{label}</span>
            <FamilyCount count={members} />
            {typeof weight === 'number' && <WeightField weight={weight} entry={label} weigh={part()} />}
            {typeof weight === 'object' && <>
              <WeightField weight={weight.on} entry={label} side="on" weigh={part('on')} />
              <span aria-hidden="true" className="text-shell-muted">:</span>
              <WeightField weight={weight.off} entry={label} side="off" weigh={part('off')} />
            </>}
          </li>;
        })}
      </ul>
    </TableCell>
    {drawn && <TableCell />}
    <TableCell />
  </TableRow>
  {set.condition && <TableRow>
    <TableRowHeader><span className="sr-only">{set.name}</span></TableRowHeader>
    <TableCell className="text-shell-muted"><StudioName id="setCondition" /></TableCell>
    <TableFieldCell><ValueField form="cell" model={set.condition} /></TableFieldCell>
    {drawn && <TableCell />}
    <TableCell />
  </TableRow>}
  </>;
}

/** An entry's weight in parts, or its `side` where entries co-occur, edited where it is drawn; its refusal is marked beside it. */
function WeightField({ weight, entry, side, weigh }: {
  weight: number; entry: string; side?: WeightSide; weigh?: (weight: number) => Promise<WeightEdit>;
}) {
  const [editing, setEditing] = useState(false);
  const [pending, setPending] = useState<{ readonly from: number; readonly to: number }>();
  const [refusal, setRefusal] = useState<string>();
  useEffect(() => setPending(undefined), [weight]);
  const shown = pending?.from === weight ? pending.to : weight;
  const label = side ? `${entry} ${studioName(side)}` : entry;
  if (!weigh) return <span className="font-mono tabular-nums text-shell-muted">{weight}</span>;
  return <span className="flex h-full items-center">
    <span className="w-12 shrink-0">
    <InlineEdit form="cell" value={String(shown)} editing={editing} onEditingChange={setEditing} aria-label={studioAccessibleName('weight', label)}
      className="px-1 font-mono tabular-nums"
      unavailable={(text) => Number(text) >= 0 && Number.isFinite(Number(text)) ? undefined : studioReason('takesWeight', studioAccessibleName('weight', label))}
      onCommit={(text) => {
        const to = Number(text);
        if (to === shown) return;
        setPending({ from: weight, to });
        setRefusal(undefined);
        void weigh(to).then((edit) => {
          if (edit.kind === 'stored') return;
          setPending(undefined);
          if (edit.kind === 'refused') setRefusal(edit.reason);
        });
      }} />
    </span>
    {refusal && <FieldProblem reason={refusal} />}
  </span>;
}

/** A variable being added: its name, which writes the variable when it is given. */
function NewVariable({ add, done, drawn }: { add(name: string): Made; done(): void; drawn: boolean }) {
  const [refusal, setRefusal] = useState<string>();
  return <TableRow>
    <TableFieldCell header>
      <span className="flex h-full min-w-0 items-center">
        <InlineEdit form="cell" value="" editing className="min-w-0 flex-1 font-mono"
          aria-label={studioName('addVariable')}
          onEditingChange={(editing) => { if (!editing && !refusal) done(); }}
          onCommit={(name) => {
            void Promise.resolve(add(name)).then((reason) => { setRefusal(reason || undefined); if (!reason) done(); });
          }} />
        {refusal && <FieldProblem reason={refusal} />}
      </span>
    </TableFieldCell>
    <TableCell /><TableCell />{drawn && <TableCell />}<TableCell />
  </TableRow>;
}

/** A Model value no variable initializes, with its problem: its Name is the choice of the variables that may initialize it. */
function UnstartedRow({ value, drawn }: { value: UnstartedValue; drawn: boolean }) {
  const [refusal, setRefusal] = useState<string>();
  const { initialize } = value;
  return <TableRow>
    <TableFieldCell header>
      <div data-field={value.anchor} className="contents">
        <Select className="w-full" aria-label={studioAccessibleName('name', value.name)} disabled={!initialize}
          value={null} items={value.variables.map(({ id, name }) => ({ value: id, label: name }))}
          onValueChange={(variable) => {
            void initialize?.(variable).then((made) => setRefusal(made || undefined));
          }} />
      </div>
    </TableFieldCell>
    <TableCell className="text-shell-muted" {...appTip(studioValueType(value.valueType))}>{value.type}</TableCell>
    <TableCell />
    {drawn && <TableCell />}
    <TableCell>
      <span className="flex min-w-0 items-center">
        <span className={primaryText}>{value.name}</span>
        <FieldProblem reason={refusal ?? value.reason} />
      </span>
    </TableCell>
  </TableRow>;
}
