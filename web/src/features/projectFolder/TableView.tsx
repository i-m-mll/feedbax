import { useQuery } from '@tanstack/react-query';
import { Columns3, Rows3 } from 'lucide-react';
import { useState } from 'react';
import { requestJson } from '@/api/request';
import { StudioRegion, studioReadState } from '@/components/activity/StudioRegion';
import { studioAccessibleName, studioName, studioReason } from '@/components/activity/studioVocabulary';
import { InspectorAddRow } from '@/components/ui/Inspector';
import { MenuItem } from '@/components/ui/Menu';
import { Select } from '@/components/ui/Select';
import { Table, TableCell, TableHeaderCell, TableRow } from '@/components/ui/Table';
import { TextField } from '@/components/ui/TextField';
import { Tree } from '@/components/ui/Tree';
import { humanizeLabel } from '@/components/values/humanizeLabel';
import {
  parseContract, type FieldDescriptor, type JsonValue, type StoredTable, type StudioAnalyzeTableValues, type StudioSavedLightHistory,
  type TableColumn,
} from '@/generated/studioContracts';
import type { FigureMemberEdit } from './FigureLayers';
import { LightResultChoice } from './SavedLightProducts';
import { StudioName, studioLabel } from '@/help/StudioName';

type Encoding = TableColumn['value'];
type Selection = NonNullable<StoredTable['select']>[string];

const variableOf = (encoding: Encoding) => typeof encoding === 'string' ? encoding : encoding.variable;
const columnBounds = { least: '4rem', greatest: '16rem' };
const formatPattern = /^\.(\d|1\d)[efg%]$/;

/** The fields a table's data offers, by name. */
export type RoleFields = Readonly<Record<string, FieldDescriptor>>;

/** The dataset's dimensions, in the order its fields first name them. */
function dimensionsOf(fields: RoleFields) {
  return [...new Set(Object.values(fields).flatMap(({ dims }) => dims))];
}

const fieldLabel = (name: string, field: FieldDescriptor | undefined) => field?.label ?? humanizeLabel(name);

/**
 * The headers a table draws: each column's own, else the default the Service gives it, else, for a column the Service
 * has not yet read, its field's label.
 */
export function tableHeaders(table: StoredTable, values: StudioAnalyzeTableValues | undefined, fields: RoleFields) {
  return table.columns.map(({ value, header }, index) => {
    const name = variableOf(value);
    return header ?? values?.columns[index]?.header ?? fieldLabel(name, fields[name]);
  });
}

/**
 * A new table of the dataset `port` offers: rows over its first dimension, a column for that dimension's coordinate
 * when it has one, and one for each variable, six columns at most.
 */
export function newTable(variables: RoleFields, coordinates: RoleFields): StoredTable | undefined {
  const first = dimensionsOf({ ...variables, ...coordinates })[0];
  if (first === undefined) return undefined;
  const label = Object.entries(coordinates).find(([, field]) => field.dims.length === 1 && field.dims[0] === first)?.[0];
  const columns = [...label ? [label] : [], ...Object.keys(variables)].slice(0, 6).map((value) => ({ value }));
  return columns.length ? { rows: [first], columns } : undefined;
}

/** A coordinate value typed as text: a number, a Boolean, or the text itself. */
function typedValue(text: string): string | number | boolean {
  if (text === 'true' || text === 'false') return text === 'true';
  const number = Number(text);
  return text && Number.isFinite(number) ? number : text;
}

const selectionText = (value: Selection | undefined) =>
  value === undefined || value === null ? '' : typeof value === 'object' ? String(value.index) : String(value);

/** The pointer, under the table, of each field the editor draws, by which a Problem lands on it. */
export const tablePlace = {
  row: (index: number) => ['rows', String(index)],
  value: (column: number) => ['columns', String(column), 'value'],
  header: (column: number) => ['columns', String(column), 'header'],
  format: (column: number) => ['columns', String(column), 'format'],
  select: (dim: string) => ['select', dim],
} as const;

/** The pointers `tablePlace` gives for `table`. */
export function tablePlaces(table: StoredTable, fields: RoleFields) {
  return [
    ...table.rows.map((_, index) => tablePlace.row(index)),
    ...table.columns.flatMap((_, index) => [tablePlace.value(index), tablePlace.header(index), tablePlace.format(index)]),
    ...dimensionsOf(fields).map(tablePlace.select),
  ];
}

/**
 * A table's Rows, Columns and Select, read against the fields its data offers. Each edit is the member edits of the
 * stored table that make it; a Problem lands on the field its place names.
 */
export function TableFields({ table, values, fields, edit, problem, refusal }: {
  table: StoredTable;
  /** The Service's reading of the table: each column's default header and default number format, if it takes one. */
  values?: StudioAnalyzeTableValues;
  fields: RoleFields;
  edit?: (label: string, edits: readonly FigureMemberEdit[]) => void;
  problem(path: readonly string[]): string | undefined;
  refusal?: string;
}) {
  const [chosen, setChosen] = useState(0);
  const dims = dimensionsOf(fields);
  const names = Object.keys(fields);
  const select = table.select ?? {};
  const column = table.columns[Math.min(chosen, table.columns.length - 1)];
  const at = Math.min(chosen, table.columns.length - 1);
  const replace = (label: string, path: readonly string[], value: JsonValue) => edit?.(label, [{ op: 'replace', path, value }]);
  const setRows = (rows: readonly string[]) => replace(studioName('rows'), ['rows'], [...rows]);
  const setColumns = (columns: readonly TableColumn[]) => replace(studioName('columns'), ['columns'], columns as unknown as JsonValue);
  const setColumn = (next: TableColumn) => setColumns(table.columns.map((item, index) => index === at ? next : item));
  const choose = (id: string) => Number(id.split(':')[1]);
  const moved = <T,>(list: readonly T[], from: number, to: number) => {
    const next = list.slice();
    [next[from], next[to]] = [next[to], next[from]];
    return next;
  };
  const shiftItems = (count: number, index: number, apply: (to: number) => void, remove?: () => void) => <>
    <MenuItem disabled={index === 0} onClick={() => apply(index - 1)}><StudioName id="moveEarlier" /></MenuItem>
    <MenuItem disabled={index === count - 1} onClick={() => apply(index + 1)}><StudioName id="moveLater" /></MenuItem>
    {remove && <MenuItem disabled={count === 1} onClick={remove}><StudioName id="remove" /></MenuItem>}
  </>;
  const message = (text: string | undefined) => text && <p role="alert">{text}</p>;
  const headers = tableHeaders(table, values, fields);
  const defaultFormat = values?.columns[at]?.format ?? undefined;
  return <div className="grid min-w-0 gap-2">
    {message(refusal)}
    <div className="grid gap-1">
      <span className="font-medium"><StudioName id="tableRows" /></span>
      <Tree aria-label={studioName('rows')} selected={[]} onSelectedChange={() => undefined}
        nodes={table.rows.map((dim, index) => ({ id: `row:${index}`, name: fieldLabel(dim, fields[dim]), glyph: <Rows3 /> }))}
        menu={edit ? (node) => {
          const index = choose(node.id);
          return shiftItems(table.rows.length, index, (to) => setRows(moved(table.rows, index, to)),
            () => setRows(table.rows.filter((_, position) => position !== index)));
        } : undefined} />
      {edit && dims.some((dim) => !table.rows.includes(dim)) && <InspectorAddRow label={studioAccessibleName('add', studioName('rows'))} help="tableRows">
        {dims.filter((dim) => !table.rows.includes(dim)).map((dim) => <MenuItem key={dim} onClick={() =>
          edit(studioName('rows'), [{ op: 'replace', path: ['rows'], value: [...table.rows, dim] },
            ...dim in select ? withoutSelection(select, dim) : []])}>{fieldLabel(dim, fields[dim])}</MenuItem>)}
      </InspectorAddRow>}
      {message(table.rows.map((_, index) => problem(tablePlace.row(index))).find(Boolean))}
    </div>
    <div className="grid gap-1">
      <span className="font-medium"><StudioName id="columns" /></span>
      <Tree aria-label={studioName('columns')} selected={column ? [`column:${at}`] : []}
        onSelectedChange={(ids) => { const id = ids.at(-1); if (id) setChosen(choose(id)); }}
        nodes={table.columns.map((item, index) => ({
          id: `column:${index}`, glyph: <Columns3 />,
          name: headers[index],
        }))}
        menu={edit ? (node) => {
          const index = choose(node.id);
          return shiftItems(table.columns.length, index, (to) => { setColumns(moved(table.columns, index, to)); setChosen(to); },
            () => setColumns(table.columns.filter((_, position) => position !== index)));
        } : undefined} />
      {edit && <InspectorAddRow {...studioLabel('addColumn')}>
        {names.map((name) => <MenuItem key={name} onClick={() => {
          setColumns([...table.columns, { value: name }]);
          setChosen(table.columns.length);
        }}>{fieldLabel(name, fields[name])}</MenuItem>)}
      </InspectorAddRow>}
      {table.columns.flatMap((_, index) => index === at ? []
        : [problem(tablePlace.value(index)), problem(tablePlace.format(index))].filter(Boolean)
          .map((text) => <p key={`${index}:${text}`} role="alert">{headers[index]} · {text}</p>))}
      {column && <div className="grid gap-1 pt-1">
        <label className="grid gap-1"><StudioName id="value" />
          <Select aria-label={studioName('value')} disabled={!edit} value={variableOf(column.value)}
            items={[...new Set([...names, variableOf(column.value)])].map((name) => ({ value: name, label: fieldLabel(name, fields[name]) }))}
            onValueChange={(name) => setColumn({
              ...column, value: typeof column.value === 'string' ? name : { ...column.value, variable: name },
            })} />
          {message(problem(tablePlace.value(at)))}
        </label>
        <label className="grid gap-1"><StudioName id="header" />
          <TextField key={JSON.stringify([at, column.header])} defaultValue={column.header ?? ''} disabled={!edit}
            placeholder={values?.columns[at]?.header ?? undefined}
            onBlur={({ currentTarget }) => {
              const header = currentTarget.value.trim() || undefined;
              if (header !== (column.header ?? undefined)) setColumn({ ...column, header });
            }}
            onKeyDown={(event) => { if (event.key === 'Enter') event.currentTarget.blur(); }} />
          {message(problem(tablePlace.header(at)))}
        </label>
        {(defaultFormat || column.format) && <FormatField key={JSON.stringify([at, column.format])} format={column.format ?? undefined}
          defaults={values?.columns[at]}
          disabled={!edit} problem={problem(tablePlace.format(at))}
          onCommit={(format) => setColumn({ ...column, format })} />}
      </div>}
    </div>
    {dims.some((dim) => !table.rows.includes(dim)) && <div className="grid gap-1">
      <span className="font-medium"><StudioName id="select" /></span>
      {dims.filter((dim) => !table.rows.includes(dim)).map((dim) => <label key={dim} className="grid gap-1">
        {fieldLabel(dim, fields[dim])}
        <TextField key={selectionText(select[dim])} defaultValue={selectionText(select[dim])} disabled={!edit}
          onBlur={({ currentTarget }) => {
            const text = currentTarget.value.trim();
            if (text === selectionText(select[dim])) return;
            edit?.(studioName('select'), text ? [{ op: 'replace', path: ['select', dim], value: typedValue(text) }]
              : withoutSelection(select, dim));
          }}
          onKeyDown={(event) => { if (event.key === 'Enter') event.currentTarget.blur(); }} />
        {message(problem(tablePlace.select(dim)))}
      </label>)}
    </div>}
  </div>;
}

/** The edits that drop `dim` from the table's selection, dropping the selection itself when nothing is left in it. */
function withoutSelection(select: NonNullable<StoredTable['select']>, dim: string): FigureMemberEdit[] {
  return Object.keys(select).length === 1 ? [{ op: 'remove', path: ['select'] }] : [{ op: 'remove', path: ['select', dim] }];
}

function FormatField({ format, defaults, disabled, problem, onCommit }: {
  format?: string;
  /** The Service's reading of the column, whose format it applies when the column states none. */
  defaults?: StudioAnalyzeTableValues['columns'][number];
  disabled: boolean; problem?: string; onCommit(format: string | undefined): void;
}) {
  const [refused, setRefused] = useState(false);
  return <label className="grid gap-1"><StudioName id="numberFormat" />
    <TextField defaultValue={format ?? ''} disabled={disabled} placeholder={defaults?.format ?? undefined} invalid={refused || !!problem}
      onBlur={({ currentTarget }) => {
        const text = currentTarget.value.trim();
        if (text && !formatPattern.test(text)) { setRefused(true); return; }
        setRefused(false);
        if ((text || undefined) !== format) onCommit(text || undefined);
      }}
      onKeyDown={(event) => { if (event.key === 'Enter') event.currentTarget.blur(); }} />
    {(refused || problem) && <p role="alert">{problem ?? studioReason('takesNumberFormat', studioName('numberFormat'))}</p>}
  </label>;
}

/** A table's current or previous product: its headers and its cells' text, as the Service formatted them. */
export function SavedTableResult({ history, name, headers }: {
  history?: StudioSavedLightHistory;
  name: string;
  /** The headers drawn before the table has a product. */
  headers: readonly string[];
}) {
  const held = [history?.result, history?.previous].some((result) => result?.products.table);
  if (!history || !held) return <TableText name={name} columns={headers.map((header) => ({ header, numeric: false }))} rows={[]} />;
  return <LightResultChoice history={history} holds={({ products }) => !!products.table} className="grid gap-2 p-2">
    {(shown) => <TableProduct key={shown.products.table} url={shown.products.table} name={name} />}
  </LightResultChoice>;
}

function TableProduct({ url, name }: { url: string; name: string }) {
  const content = useQuery({
    queryKey: ['saved-table', url],
    queryFn: async ({ signal }) => parseContract('TableContent', await requestJson(url, { signal })),
    staleTime: Infinity,
  });
  return <StudioRegion state={studioReadState('values', content.data, content.error, () => { void content.refetch(); })}>
    {content.data && <TableText name={name} columns={content.data.columns} rows={content.data.rows} />}
  </StudioRegion>;
}

function TableText({ name, columns, rows }: {
  name: string; columns: readonly { header: string; numeric: boolean }[]; rows: readonly (readonly string[])[];
}) {
  return <Table aria-label={studioAccessibleName('table', name)} columns={columns.map(() => columnBounds)}>
    <thead><tr>{columns.map(({ header, numeric }, index) =>
      <TableHeaderCell key={index} className={numeric ? 'text-right' : undefined}>{header}</TableHeaderCell>)}</tr></thead>
    <tbody>{rows.map((row, index) => <TableRow key={index}>
      {row.map((text, column) => <TableCell key={column}
        className={columns[column]?.numeric ? 'text-right tabular-nums' : undefined}>{text}</TableCell>)}
    </TableRow>)}</tbody>
  </Table>;
}
