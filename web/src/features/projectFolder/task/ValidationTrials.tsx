import clsx from 'clsx';
import { ChevronRight } from 'lucide-react';
import { Fragment, useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { authoringCatalogQuery, readValidationMembers } from '@/api/studioAuthoring';
import { studioAccessibleName, studioName } from '@/components/activity/studioVocabulary';
import { IconButton } from '@/components/ui/Button';
import { FieldProblem } from '@/components/ui/FieldProblem';
import { InlineEdit } from '@/components/ui/InlineEdit';
import { Inspector } from '@/components/ui/Inspector';
import { MenuItem } from '@/components/ui/Menu';
import { Section } from '@/components/ui/Section';
import {
  Table, TableAddColumn, TableCell, TableFieldCell, TableHeaderCell, TableHeaderRow, TableRow, type TableColumn,
} from '@/components/ui/Table';
import { reasonOf, type FieldModel } from '@/components/values/fieldModel';
import { rawField } from '@/components/values/adapters/raw';
import { ValueField } from '@/components/values/ValueField';
import type {
  JsonValue, ProjectValueEdit, StoredTaskDocument, StoredValidationTrial, StudioValidationMember,
} from '@/generated/studioContracts';
import { StudioName, studioLabel } from '@/help/StudioName';
import { authoredPointer } from '../authoredEdits';
import { FamilyCount, FamilyOver, type FamilyAdd } from '../FamilyOver';
import { changedAt, familyFacts, familyOver, trialField, type Commit, type TrialView } from '../StudioTrialAuthoring';
import { taskVariableName } from './setEntries';

type Group = 'variables' | 'epoch_steps';

/** A column of the table: a variable the trials give, or an epoch whose steps they give, headed by its label. */
interface TrialColumn {
  readonly group: Group;
  readonly id: string;
  readonly label: string;
}

const nameColumn: TableColumn = { least: '6rem', greatest: '16rem' };
const overColumn: TableColumn = { least: '4rem', greatest: '10rem' };
const valueColumn: TableColumn = { least: '6rem' };
/** The height the members of an open family scroll inside. */
const membersHeight = 'max-h-[calc(var(--row-height)*8)]';

const has = (record: object | undefined, key: string) => !!record && Object.prototype.hasOwnProperty.call(record, key);
const trialPath = (key: string, ...rest: string[]) => authoredPointer(['validation_trials', key, ...rest]);
const shownValue = (value: JsonValue | undefined) => value === undefined ? '' : typeof value === 'string' ? value : JSON.stringify(value);

/** The trials' columns: the Task's variables and epochs, in its order, that any trial gives. */
function trialColumns(view: TrialView, task: StoredTaskDocument): TrialColumn[] {
  const trials = Object.values(task.validation_trials ?? {});
  const given = (group: Group) => new Set(trials.flatMap((trial) => Object.keys(trial[group] ?? {})));
  const variables = given('variables');
  const epochs = given('epoch_steps');
  return [
    ...Object.entries(task.variables).flatMap(([id, variable]) => variables.has(id)
      ? [{ group: 'variables' as const, id, label: taskVariableName(view, id, variable).name }] : []),
    ...Object.entries(task.epochs).flatMap(([id, epoch]) => epochs.has(id) ? [{ group: 'epoch_steps' as const, id, label: epoch.label }] : []),
  ];
}

/** The first Problem the read states of the trial `key` at `rest` within it, exactly there. */
function problemAt(view: TrialView, key: string, ...rest: string[]) {
  const path = ['validation_trials', key, ...rest];
  return view.problems.find((problem) => problem.path?.length === path.length && path.every((part, index) => String(problem.path![index]) === part))?.reason;
}

/** The field of a value the trial gives, or none while the read that projects it is pending. */
function cellField(view: TrialView, key: string, column: TrialColumn, commit?: Commit): FieldModel | undefined {
  const path = ['validation_trials', key, column.group, column.id];
  const pointer = authoredPointer(['task', ...path]);
  const projection = view.fields.find((field) => field.path === pointer);
  return projection && trialField(view, projection, column.label, undefined, {
    id: `${key}:${column.group}:${column.id}`, changed: changedAt(view, 'task', authoredPointer(path), commit),
    commit: commit && ((edit) => commit(studioAccessibleName('set', column.label), { kind: 'expression', path: pointer, edit })),
  });
}

/** The members of the validation trial family `key`, read from the rules process when `enabled`. */
function useMembers(key: string, trial: StoredValidationTrial, enabled: boolean) {
  const queryClient = useQueryClient();
  return useQuery({
    queryKey: ['validation-members', key, trial] as const,
    queryFn: async ({ signal }) => {
      const { rules } = await queryClient.fetchQuery(authoringCatalogQuery);
      if (!rules) throw new Error('Studio started no rules process.');
      return readValidationMembers(rules, { key, trial }, signal);
    },
    enabled, staleTime: Infinity,
  });
}

/** A family's members, read-only, scrolling inside a fixed height: each its name and the values it gives. */
function Members({ trialKey, trial, columns, choose }: {
  trialKey: string; trial: StoredValidationTrial; columns?: readonly TrialColumn[]; choose?: () => void;
}) {
  const read = useMembers(trialKey, trial, true);
  const answer = read.data;
  if (answer?.kind === 'refused') return <FieldProblem reason={answer.reason} />;
  const members: readonly StudioValidationMember[] = answer?.members ?? [];
  return <div className={clsx(membersHeight, 'overflow-y-auto')} data-members={trialKey} onPointerDown={choose}>
    <table aria-label={studioAccessibleName('members', trial.label)} className="w-full text-sm text-shell-muted">
      <tbody>{members.map((member, index) => <tr key={index} className="h-row">
        <th scope="row" className="truncate px-row-inline pl-6 text-left font-normal">{member.label}</th>
        {columns?.map(({ group, id }) => <td key={`${group}:${id}`} className="truncate px-row-inline font-mono">
          {shownValue(member[group][id])}
        </td>)}
      </tr>)}</tbody>
    </table>
  </div>;
}

/** A trial being added: its name, which writes the trial, starting with the values of the trial above it. */
function NewTrial({ add, done, span }: { add(name: string): Promise<string | undefined>; done(): void; span: number }) {
  const [refusal, setRefusal] = useState<string>();
  return <TableRow>
    <TableFieldCell header>
      <span className="flex h-full min-w-0 items-center">
        <InlineEdit form="cell" value="" editing className="min-w-0 flex-1" aria-label={studioName('addTrial')}
          onEditingChange={(editing) => { if (!editing && !refusal) done(); }}
          onCommit={(name) => { void add(name).then((reason) => { setRefusal(reason); if (!reason) done(); }); }} />
        {refusal && <FieldProblem reason={refusal} />}
      </span>
    </TableFieldCell>
    {Array.from({ length: span }, (_, index) => <TableCell key={index} />)}
  </TableRow>;
}

/** A value a trial does not give: its Problem, and typing a value gives it. */
function EmptyCell({ at, label, reason, give }: { at: string; label: string; reason?: string; give?: (text: string) => void }) {
  const [editing, setEditing] = useState(false);
  return <TableFieldCell data-cell={at}>
    <span className="flex h-full min-w-0 items-center">
      {give ? <InlineEdit form="cell" value="" editing={editing} onEditingChange={setEditing} empty=""
        className="min-w-0 flex-1 font-mono" aria-label={studioAccessibleName('set', label)} onCommit={give} /> : <span className="flex-1" />}
      {reason && <FieldProblem reason={reason} />}
    </span>
  </TableFieldCell>;
}

/**
 * The validation trials as a table: Name, Over, then a column for each variable the trials give, under Variables,
 * and for each epoch whose steps they give, under Epoch Steps, each headed by its label. A family's row opens to its
 * members. The foot's `[+]` adds a trial that starts with the values of the trial above it; the header's `[+]` lists
 * the variables and epochs the trials do not give yet.
 */
export function ValidationTrials({ view, commit, selected, select }: {
  view: TrialView; commit?: Commit; selected?: string; select(id: string): void;
}) {
  const [adding, setAdding] = useState(false);
  const [renaming, setRenaming] = useState<string>();
  const [open, setOpen] = useState<ReadonlySet<string>>(new Set());
  const [refusal, setRefusal] = useState<string>();
  const task = 'variables' in view.task ? view.task : undefined;
  if (!task) return null;
  const trials = Object.entries(task.validation_trials ?? {});
  if (!trials.length && !commit) return null;
  const columns = trialColumns(view, task);
  const variables = columns.filter(({ group }) => group === 'variables');
  const epochs = columns.filter(({ group }) => group === 'epoch_steps');
  const save = (name: string, edits: ProjectValueEdit[]) => commit?.(name, { kind: 'task', edits });
  const structure = async (name: string, change: Parameters<Commit>[1] & { kind: 'structure' }) => reasonOf(await commit!(name, change));
  const missing = [
    ...Object.entries(task.variables).filter(([id]) => !variables.some((column) => column.id === id))
      .map(([id, variable]) => ({ member: 'variable' as const, id, label: taskVariableName(view, id, variable).name })),
    ...Object.entries(task.epochs).filter(([id, epoch]) => epoch.end.kind === 'length' && !epochs.some((column) => column.id === id))
      .map(([id, epoch]) => ({ member: 'epoch' as const, id, label: epoch.label })),
  ];
  const toggle = (key: string) => setOpen((current) => {
    const next = new Set(current);
    if (!next.delete(key)) next.add(key);
    return next;
  });
  return <div className="grid min-w-0 gap-1">
    {refusal && <p role="alert">{refusal}</p>}
    <Table aria-label={studioName('validationTrials')} held={1}
      columns={[nameColumn, overColumn, ...columns.map(() => valueColumn)]}
      addRow={commit && { ...studioLabel('addTrial'), onAdd: () => setAdding(true), disabled: adding }}
      addColumn={commit && { ...studioLabel('addColumn'), disabled: !trials.length || !missing.length,
        items: missing.map(({ member, id, label }) => <MenuItem key={`${member}:${id}`} onClick={() => {
          void structure(studioAccessibleName('add', label), { kind: 'structure', changes: [{ op: 'add_validation_column', member, id }] })
            .then(setRefusal);
        }}>{label}</MenuItem>) }}>
      <thead>
        {columns.length > 0 && <TableHeaderRow>
          <TableHeaderCell scope="col" rowSpan={2}><StudioName id="name" /></TableHeaderCell>
          <TableHeaderCell scope="col" rowSpan={2}><StudioName id="over" /></TableHeaderCell>
          {variables.length > 0 && <TableHeaderCell scope="colgroup" colSpan={variables.length}><StudioName id="variables" /></TableHeaderCell>}
          {epochs.length > 0 && <TableHeaderCell scope="colgroup" colSpan={epochs.length}><StudioName id="epochSteps" /></TableHeaderCell>}
          {commit && <TableHeaderCell />}
        </TableHeaderRow>}
        <TableHeaderRow>
          {!columns.length && <>
            <TableHeaderCell scope="col"><StudioName id="name" /></TableHeaderCell>
            <TableHeaderCell scope="col"><StudioName id="over" /></TableHeaderCell>
          </>}
          {columns.map(({ group, id, label }) => <TableHeaderCell key={`${group}:${id}`} scope="col" className="!top-row">{label}</TableHeaderCell>)}
          {commit && <TableAddColumn />}
        </TableHeaderRow>
      </thead>
      <tbody>{trials.map(([key, trial]) => {
        const chosen = selected === `trial:${key}`;
        const pick = () => { if (!chosen) select(`trial:${key}`); };
        const count = trial.over ? familyFacts(view, 'task', ['validation_trials', key])?.member_count : undefined;
        const opened = open.has(key) && count != null;
        const rowProblem = problemAt(view, key) ?? problemAt(view, key, 'label');
        const indices = Object.keys(trial.over ?? {});
        return <Fragment key={key}>
          <TableRow data-trial={key} selected={chosen} onPointerDown={pick} onFocusCapture={pick}
            menu={commit && { label: studioAccessibleName('validationTrials', trial.label), items: <>
              <MenuItem onClick={() => setRenaming(key)}><StudioName id="rename" /></MenuItem>
              <MenuItem onClick={() => { void save(studioAccessibleName('remove', trial.label), [{ op: 'remove', path: trialPath(key) }]); }}>
                <StudioName id="remove" />
              </MenuItem>
            </> }}>
            <TableFieldCell header>
              <span className="flex h-full min-w-0 items-center">
                {count != null && <IconButton variant="ghost" size="mark" aria-expanded={opened} label={studioAccessibleName('members', trial.label)}
                  icon={<ChevronRight aria-hidden="true" className={clsx('transition-transform', opened && 'rotate-90')} />}
                  onPointerDown={(event) => event.stopPropagation()} onClick={() => toggle(key)} />}
                {commit ? <InlineEdit form="cell" value={trial.label} editing={renaming === key} className="min-w-0 flex-1"
                  aria-label={studioAccessibleName('rename', trial.label)}
                  onEditingChange={(editing) => setRenaming(editing ? key : undefined)}
                  onCommit={(next) => { if (next !== trial.label) void save(studioAccessibleName('set', studioName('name')), [
                    { op: 'replace', path: trialPath(key, 'label'), value: next }]); }} />
                  : <span className="min-w-0 flex-1 truncate px-row-inline">{trial.label}</span>}
                <FamilyCount count={count} />
                {rowProblem && <FieldProblem reason={rowProblem} />}
              </span>
            </TableFieldCell>
            <TableCell className="text-shell-muted">
              {indices.join(', ')}{indices.length > 1 && trial.combination === 'zip' && <> · <StudioName id="zip" /></>}
            </TableCell>
            {columns.map((column) => {
              const { group, id, label } = column;
              const at = `${group}:${id}`;
              if (!has(trial[group], id)) return <EmptyCell key={at} at={at} label={label} reason={problemAt(view, key, group, id)}
                give={commit && ((text) => { void save(studioAccessibleName('set', label), [has(trial, group)
                  ? { op: 'add', path: trialPath(key, group, id), value: text }
                  : { op: 'add', path: trialPath(key, group), value: { [id]: text } }]); })} />;
              const field = cellField(view, key, column, commit);
              return field ? <TableFieldCell key={at} data-cell={at}><ValueField form="cell" model={field} /></TableFieldCell>
                : <TableCell key={at} data-cell={at} className="font-mono text-shell-muted">{shownValue(trial[group]?.[id])}</TableCell>;
            })}
          </TableRow>
          {opened && <tr><td colSpan={2 + columns.length + (commit ? 1 : 0)} className="p-0">
            <Members trialKey={key} trial={trial} columns={columns} choose={pick} />
          </td></tr>}
        </Fragment>;
      })}
      {adding && commit && <NewTrial span={1 + columns.length} done={() => setAdding(false)}
        add={(name) => structure(studioName('addTrial'), { kind: 'structure', changes: [{ op: 'add_validation_trial', name }] })} />}
      </tbody>
    </Table>
  </div>;
}

/**
 * The Inspector of a validation trial: its Name, its Over group, whose `[+]` makes a plain trial a family, the members
 * a family stands for, and the values it gives the Task's variables and the steps it gives its epochs.
 */
export function ValidationTrialInspector({ view, commit, id }: { view: TrialView; commit?: Commit; id: string }) {
  const trial = 'variables' in view.task ? view.task.validation_trials?.[id] : undefined;
  if (!trial) return null;
  const member = ['validation_trials', id];
  const over = familyOver(view, 'task', member, trial, commit);
  const count = trial.over ? familyFacts(view, 'task', member)?.member_count : undefined;
  const write = (change: Parameters<Commit>[1] & { kind: 'structure' }) => commit!(studioName('addFamilyIndex'), change).then(reasonOf);
  const add: FamilyAdd | undefined = commit && {
    rule: (index, rule) => write({ kind: 'structure', changes: [{ op: 'set_validation_index', trial: id, index, rule }] }),
    value: (index, label, value) => write({ kind: 'structure', changes: [{ op: 'add_validation_index_value', trial: id, index, label, value }] }),
  };
  const given = (group: Group) => Object.keys(trial[group] ?? {}).flatMap((key) => {
    const column = trialColumns(view, view.task as StoredTaskDocument).find((each) => each.group === group && each.id === key);
    const field = column && cellField(view, id, column, commit);
    return field ? [field] : [];
  });
  const name = rawField({ id: `${id}:label`, ...studioLabel('name'), type: { kind: 'string' }, value: trial.label,
    changed: changedAt(view, 'task', trialPath(id, 'label'), commit),
    change: commit && ((value: JsonValue) => typeof value === 'string' && value.trim()
      ? commit(studioAccessibleName('set', studioName('name')), { kind: 'task', edits: [{ op: 'replace', path: trialPath(id, 'label'), value: value.trim() }] })
      : undefined) });
  const groups = [['variables', given('variables')], ['epochSteps', given('epoch_steps')]] as const;
  return <Inspector name={trial.label} type={<StudioName id="validationTrials" />}>
    <ValueField key={trial.label} model={name} />
    {(over || add) && <FamilyOver indices={over?.indices ?? []} combination={over?.combination} add={add} />}
    {count != null && <Section level="group" name={studioName('members')} help="members" bodyClassName="grid gap-1"
      actions={<FamilyCount count={count} />}>
      <Members trialKey={id} trial={trial} />
    </Section>}
    {groups.map(([group, fields]) => fields.length > 0 && <Section key={group} level="group" name={studioName(group)} help={group} bodyClassName="grid gap-1">
      {fields.map((field) => <ValueField key={field.id + JSON.stringify(field.value ?? field.text)} model={field} />)}
    </Section>)}
  </Inspector>;
}
