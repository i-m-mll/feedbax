import { MoreHorizontal, Plus } from 'lucide-react';
import { useState } from 'react';
import { studioAccessibleName, studioFormat, studioName, studioReason } from '@/components/activity/studioVocabulary';
import { IconButton } from '@/components/ui/Button';
import { FieldProblem } from '@/components/ui/FieldProblem';
import { FieldRow } from '@/components/ui/FieldRow';
import { TextField } from '@/components/ui/TextField';
import { InlineEdit } from '@/components/ui/InlineEdit';
import { Menu, MenuContent, MenuItem, MenuTrigger } from '@/components/ui/Menu';
import { Section } from '@/components/ui/Section';
import type { FieldModel } from '@/components/values/fieldModel';
import { ValueField } from '@/components/values/ValueField';
import { studioLabel } from '@/help/StudioName';

/** One value of a named-value rule: the Service's name for it, the field of its value, and how to rename or remove it. */
export interface FamilyValue {
  readonly name: string;
  readonly field: FieldModel;
  readonly rename?: (name: string) => void;
  readonly remove?: () => void;
}

/**
 * One index of a family: its name as authored, and either the field of its text rule or the values of its named-value
 * rule, as the Service names them.
 */
export interface FamilyIndex {
  readonly name: string;
  readonly rule?: FieldModel;
  readonly values?: readonly FamilyValue[];
  readonly remove?: () => void;
}

/**
 * How a family gains a family index or a named value. Each writes at once and answers with its refusal, or nothing
 * once it is written: an index is written when it has a rule or a first value.
 */
export interface FamilyAdd {
  /** Gives the family index `index` the text rule `rule`. */
  rule(index: string, rule: string): Promise<string | undefined>;
  /** Gives the family index `index` the value `value` named `label`. */
  value(index: string, label: string, value: string): Promise<string | undefined>;
}

const indexName = /^[A-Za-z_][A-Za-z0-9_]*$/;

/** The muted count after a family member's name: how many members it generates, or nothing while its rule has a Problem. */
export function FamilyCount({ count }: { count: number | null | undefined }) {
  return count == null ? null : <span className="shrink-0 text-shell-muted tabular-nums">{studioFormat('memberCount', { count })}</span>;
}

/** A family member's name with its count, where it has one, as text: `Initial position {axis} {sign} × 4`. */
export function familyText(name: string, count: number | null | undefined) {
  return count == null ? name : `${name} ${studioFormat('memberCount', { count })}`;
}

/** The removals of an index or of a named value, in a menu named for what they remove from. */
function IndexMenu({ of, items }: { of: string; items: readonly { name: string; remove: () => void }[] }) {
  return <Menu>
    <MenuTrigger render={<IconButton variant="ghost" size="mark" label={studioAccessibleName('remove', of)}
      icon={<MoreHorizontal aria-hidden="true" />} />} />
    <MenuContent aria-label={studioAccessibleName('remove', of)}>
      {items.map(({ name, remove }) => <MenuItem key={name} onClick={remove}>{studioAccessibleName('remove', name)}</MenuItem>)}
    </MenuContent>
  </Menu>;
}

function NamedValue({ value }: { value: FamilyValue }) {
  const [editing, setEditing] = useState(false);
  return <div className="grid gap-0.5">
    {value.rename ? <InlineEdit form="cell" value={value.name} editing={editing} onEditingChange={setEditing}
      aria-label={studioAccessibleName('rename', value.name)}
      className="min-w-0 text-xs text-shell-muted"
      onCommit={(next) => { if (next.trim() && next.trim() !== value.name) value.rename!(next.trim()); }} />
      : <span className="text-xs text-shell-muted">{value.name}</span>}
    <ValueField key={value.name + JSON.stringify(value.field.value ?? value.field.text)} model={value.field} />
  </div>;
}

function AddButton({ id, onClick }: { id: 'addFamilyIndex' | 'addIndexValue'; onClick(): void }) {
  const { label, help } = studioLabel(id);
  return <IconButton variant="ghost" size="mark" label={label} help={help} icon={<Plus aria-hidden="true" strokeWidth={3} />}
    onClick={onClick} />;
}

/** Text typed into a field and written with Enter or on leaving it; `write` answers with its refusal, marked beside it. */
function WrittenText({ name, of, write, autoFocus }: {
  name: 'value' | 'over'; of: string; write(text: string): Promise<string | undefined> | undefined; autoFocus?: boolean;
}) {
  const [text, setText] = useState('');
  const [refusal, setRefusal] = useState<string>();
  const send = () => {
    const typed = text.trim();
    if (!typed) return;
    void write(typed)?.then((reason) => { setRefusal(reason); if (!reason) setText(''); });
  };
  return <TextField aria-label={studioAccessibleName(name, of)} value={text} onValueChange={setText} autoFocus={autoFocus} invalid={!!refusal}
    trailing={refusal && <FieldProblem reason={refusal} />}
    onBlur={send} onKeyDown={(event) => { if (event.key === 'Enter') send(); }} />;
}

/** A named value being added to the index `index`: its name, then its value, which writes it. */
function NewValue({ index, add, done }: { index: string; add: FamilyAdd; done(): void }) {
  const [label, setLabel] = useState('');
  return <div className="grid grid-cols-[minmax(0,1fr)_minmax(0,2fr)] gap-1">
    <TextField aria-label={studioAccessibleName('name', index)} value={label} onValueChange={setLabel} autoFocus />
    <WrittenText name="value" of={label.trim() || index}
      write={(value) => label.trim() ? add.value(index, label.trim(), value).then((reason) => { if (!reason) done(); return reason; }) : undefined} />
  </div>;
}

/** The `[+]` beneath an index's values, which opens a named value's fields. */
function AddValue({ index, add }: { index: string; add: FamilyAdd }) {
  const [adding, setAdding] = useState(false);
  return adding ? <NewValue index={index} add={add} done={() => setAdding(false)} /> : <span><AddButton id="addIndexValue" onClick={() => setAdding(true)} /></span>;
}

/**
 * A family index named and not yet written: a field for its text rule, or the `[+]` of a first named value. Either
 * writes the index.
 */
function UnwrittenIndex({ name, add, done }: { name: string; add: FamilyAdd; done(): void }) {
  return <FieldRow label={name}>
    <div className="grid gap-1">
      <WrittenText name="over" of={name} autoFocus
        write={(rule) => add.rule(name, rule).then((reason) => { if (!reason) done(); return reason; })} />
      <AddValue index={name} add={{ ...add, value: (index, label, value) => add.value(index, label, value).then((reason) => {
        if (!reason) done();
        return reason;
      }) }} />
    </div>
  </FieldRow>;
}

/** The name of a family index being added, which holds the index until it is written. */
function NewIndexName({ taken, done }: { taken: readonly string[]; done(name?: string): void }) {
  const [text, setText] = useState('');
  const typed = text.trim();
  const refusal = typed && !indexName.test(typed) ? studioReason('takesIndexName', typed) : undefined;
  const name = () => typed && !refusal && !taken.includes(typed) ? typed : undefined;
  return <TextField aria-label={studioName('addFamilyIndex')} value={text} onValueChange={setText} autoFocus invalid={!!refusal}
    className="font-mono" trailing={refusal && <FieldProblem reason={refusal} />}
    onBlur={() => done(name())}
    onKeyDown={(event) => {
      if (event.key === 'Enter' && !refusal) done(name());
      if (event.key === 'Escape') done();
    }} />;
}

/**
 * A family's Over group: each index in `over` order, then how they combine when there are two or more. With `add`,
 * its `[+]` names a new index, held here until its rule or first value writes it, and each index of named values
 * takes another.
 */
export function FamilyOver({ indices, combination, add }: { indices: readonly FamilyIndex[]; combination?: FieldModel; add?: FamilyAdd }) {
  const [naming, setNaming] = useState(false);
  const [unwritten, setUnwritten] = useState<readonly string[]>([]);
  const removable = indices.flatMap(({ name, remove }) => remove ? [{ name, remove }] : []);
  const pending = unwritten.filter((name) => !indices.some((index) => index.name === name));
  return <Section level="group" name={studioName('over')} help={'over'} bodyClassName="grid gap-1"
    actions={(add || removable.length > 0) && <>
      {add && <AddButton id="addFamilyIndex" onClick={() => setNaming(true)} />}
      {removable.length > 0 && <IndexMenu of={studioName('over')} items={removable} />}
    </>}>
    {indices.map(({ name, rule, values }) => {
      if (rule) return <ValueField key={name + JSON.stringify(rule.value ?? rule.text)} model={rule} />;
      const removableValues = (values ?? []).flatMap((value) => value.remove ? [{ name: value.name, remove: value.remove }] : []);
      return <FieldRow key={name} label={name}
        actions={removableValues.length > 0 && <IndexMenu of={name} items={removableValues} />}>
        <div className="grid gap-1">
          {values?.map((value) => <NamedValue key={value.name} value={value} />)}
          {add && <AddValue index={name} add={add} />}
        </div>
      </FieldRow>;
    })}
    {add && pending.map((name) => <UnwrittenIndex key={name} name={name} add={add}
      done={() => setUnwritten((current) => current.filter((each) => each !== name))} />)}
    {naming && <NewIndexName taken={[...indices.map(({ name }) => name), ...pending]} done={(name) => {
      setNaming(false);
      if (name) setUnwritten((current) => [...current, name]);
    }} />}
    {indices.length > 1 && combination && <ValueField model={combination} />}
  </Section>;
}
