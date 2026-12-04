import { ArrowUpRight } from 'lucide-react';
import { useEffect, useState, type ReactNode } from 'react';
import { studioAccessibleName, studioFormat, studioName, studioReason } from '@/components/activity/studioVocabulary';
import { Button } from '@/components/ui/Button';
import { FieldProblem } from '@/components/ui/FieldProblem';
import { FieldRow } from '@/components/ui/FieldRow';
import { InlineEdit } from '@/components/ui/InlineEdit';
import { Inspector } from '@/components/ui/Inspector';
import { MenuItem } from '@/components/ui/Menu';
import { Select } from '@/components/ui/Select';
import {
  Table, TableCell, TableFieldCell, TableHeaderCell, TableHeaderRow, TableRow, TableRowHeader, type TableColumn,
} from '@/components/ui/Table';
import { ValueField } from '@/components/values/ValueField';
import type { StudioCommand } from '@/features/projectWindow/studioCommands';
import { StudioName, studioLabel } from '@/help/StudioName';
import { FamilyCount } from '../FamilyOver';
import type { SetSampling, TaskSelection, TaskSet, WeightEdit, WeightSide } from './taskModel';

/** What a step does with the Sets it uses in trials, beyond what each Set's row edits. */
export interface TaskSetUses {
  /** Shows the Set view on the Set document `set`. */
  readonly open: (set: string) => void;
  /** Use Across Runs on the use `axis`. */
  readonly toSweep?: (axis: string) => StudioCommand;
  /** Stops using a Set in trials: the use `axis` of the Set named `name`. */
  readonly remove?: (axis: string, name: string) => void;
  /** The items of the table's `[+]`: the Sets the step can use, and New Set. */
  readonly add?: ReactNode;
  /** The step's name while only some of its runs are selected: an edit here is stored for every run. */
  readonly every?: string;
}

const samplings: readonly SetSampling[] = ['listed', 'weighted', 'cooccurring'];
const samplingItems = samplings.map((value) => ({ value, ...studioLabel(value) }));
const columns: readonly TableColumn[] = [{ least: '6rem', greatest: '16rem' }, { least: '8rem', greatest: '10rem' }, { least: '10rem' }];
const percent = new Intl.NumberFormat(undefined, { style: 'percent', maximumFractionDigits: 1 });

/** A Set's name, which shows the Set view on it. */
function SetLink({ set, open }: { set: TaskSet; open: TaskSetUses['open'] }) {
  return <Button variant="bare" size="content" align="start" data-opens-set={set.set}
    className="flex min-w-0 items-center gap-1 underline-offset-2 hover:underline" onClick={() => open(set.set)}>
    <span className="truncate">{set.name}</span><ArrowUpRight aria-hidden="true" className="size-3 shrink-0 text-shell-muted" />
  </Button>;
}

/** A Set's Sampling, as a choice; its refusal is marked beside it. */
function SamplingChoice({ set, className }: { set: TaskSet; className?: string }) {
  const [refusal, setRefusal] = useState<string>();
  return <Select className={className} aria-label={studioAccessibleName('sampling', set.name)} value={set.sampling}
    items={samplingItems} disabled={!set.sample} trailing={refusal && <FieldProblem reason={refusal} />}
    onValueChange={(sampling) => {
      if (sampling === set.sampling) return;
      void set.sample?.(sampling).then((reason) => setRefusal(reason || undefined));
    }} />;
}

/** The Sets a step uses in trials: each a row of its Set, Sampling and Condition, its menu holding Use Across Runs and Remove. */
export function TaskSets({ sets, uses, selected, select }: {
  sets: readonly TaskSet[]; uses: TaskSetUses; selected?: TaskSelection; select(selection: TaskSelection): void;
}) {
  return <Table aria-label={studioName('sets')} columns={columns} held={1}
    addRow={uses.add ? { ...studioLabel('addSet'), items: uses.add } : undefined}>
    <thead><TableHeaderRow>
      <TableHeaderCell scope="col"><StudioName id="set" /></TableHeaderCell>
      <TableHeaderCell scope="col"><StudioName id="sampling" /></TableHeaderCell>
      <TableHeaderCell scope="col"><StudioName id="setCondition" /></TableHeaderCell>
    </TableHeaderRow></thead>
    <tbody>{sets.map((set) => {
      const chosen = selected?.kind === 'set' && selected.id === set.axis;
      const pick = () => { if (!chosen) select({ kind: 'set', id: set.axis }); };
      const toSweep = uses.toSweep?.(set.axis);
      return <TableRow key={set.axis} data-set-use={set.axis} selected={chosen} onPointerDown={pick} onFocusCapture={pick}
        menu={(toSweep || uses.remove) && { label: studioAccessibleName('set', set.name), items: <>
          {toSweep && <MenuItem disabled={!toSweep.enabled} onClick={() => toSweep.run()}>{toSweep.title}</MenuItem>}
          {uses.remove && <MenuItem onClick={() => uses.remove!(set.axis, set.name)}><StudioName id="remove" /></MenuItem>}
        </> }}>
        <TableRowHeader><SetLink set={set} open={uses.open} /></TableRowHeader>
        <TableFieldCell><SamplingChoice set={set} className="w-full" /></TableFieldCell>
        {set.sampling === 'listed' || !set.condition ? <TableCell />
          : <TableFieldCell><ValueField form="cell" model={set.condition} /></TableFieldCell>}
      </TableRow>;
    })}</tbody>
  </Table>;
}

/**
 * A Set used in trials, in the Inspector: its Sampling and Condition, and its weights in parts with the chance each
 * gives, which is worked out from the parts and not edited. Listed sampling has no weights.
 */
export function TaskSetInspector({ set, uses }: { set: TaskSet; uses: TaskSetUses }) {
  const weighted = set.sampling === 'weighted';
  const part = (entry: string | null, side?: WeightSide) => set.weigh && ((value: number) => set.weigh!(entry, side, value));
  return <Inspector name={<SetLink set={set} open={uses.open} />}
    type={uses.every ? studioFormat('everyRunOf', { step: uses.every }) : studioName('set')}>
    <FieldRow {...studioLabel('sampling')}><SamplingChoice set={set} className="w-full" /></FieldRow>
    {set.sampling !== 'listed' && set.condition && <ValueField model={set.condition} />}
    {set.sampling !== 'listed' && <FieldRow {...studioLabel('weights')}>
      <table aria-label={studioAccessibleName('weights', set.name)} className="w-full text-sm">
        <thead><tr className="text-shell-muted">
          <th scope="col" />
          {weighted ? <th scope="col" className="text-right font-normal"><StudioName id="part" /></th> : <>
            <th scope="col" className="text-right font-normal"><StudioName id="on" /></th>
            <th scope="col" className="text-right font-normal"><StudioName id="off" /></th>
          </>}
          <th scope="col" className="text-right font-normal"><StudioName id="chance" /></th>
        </tr></thead>
        <tbody>{set.entries.map(({ id, label, weight, chance, members }) => <tr key={id ?? ''} data-entry={id ?? ''}>
          <th scope="row" className="font-normal"><span className="flex min-w-0 items-center gap-1 text-left">
            <span className="truncate">{label}</span><FamilyCount count={members} />
          </span></th>
          {typeof weight === 'number' && <td><WeightField weight={weight} entry={label} weigh={part(id)} /></td>}
          {typeof weight === 'object' && <>
            <td><WeightField weight={weight.on} entry={label} side="on" weigh={part(id, 'on')} /></td>
            <td><WeightField weight={weight.off} entry={label} side="off" weigh={part(id, 'off')} /></td>
          </>}
          <td data-chance="" className="text-right font-mono tabular-nums text-shell-muted">
            {chance === undefined ? null : percent.format(chance)}
          </td>
        </tr>)}</tbody>
      </table>
    </FieldRow>}
  </Inspector>;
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
  if (!weigh) return <span className="block text-right font-mono tabular-nums text-shell-muted">{weight}</span>;
  return <span className="flex items-center justify-end">
    <span className="w-14 shrink-0">
    <InlineEdit form="cell" value={String(shown)} editing={editing} onEditingChange={setEditing} aria-label={studioAccessibleName('weight', label)}
      className="px-1 text-right font-mono tabular-nums"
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
