import { ChartLine, Database, LayoutPanelTop, Minus, Palette, RectangleHorizontal, ScatterChart, Spline } from 'lucide-react';
import { useEffect, useState, type ReactNode } from 'react';
import { studioFormat, studioName, studioParameterLabel, studioReason, type StudioNameId } from '@/components/activity/studioVocabulary';
import { NameLoading } from '@/components/activity/StudioRegion';
import { InspectorAddRow } from '@/components/ui/Inspector';
import { MenuItem } from '@/components/ui/Menu';
import { Tree } from '@/components/ui/Tree';
import { rawField } from '@/components/values/adapters/raw';
import type { FieldModel, FieldOption, StoredChoice } from '@/components/values/fieldModel';
import { ValueField } from '@/components/values/ValueField';
import type { ListedValues } from '@/components/values/adapters/listedValues';
import type {
  ColorEncoding, ContinuousColorScale, IndexSelection, JsonValue, StudioCoordinateChoice as CoordinateChoice, StudioFigurePort as FigurePort, OrdinalColorScale, StoredFigureDocument,
  LineStyle, StoredFigurePanel, StoredLineLayer, StudioAnalyzeFigureValues, StudioFigureBinding, StudioFigureColorScaleValues, StudioFigureLayerValues, StoredPointsLayer, StoredRuleLayer, StoredSpanLayer, StoredTrajectoryLayer, VariableBinding,
} from '@/generated/studioContracts';
import type { HelpId } from '@/help/studioHelp';
import { StudioName, studioLabel } from '@/help/StudioName';
import type { BindingStatus, PartNames } from './figureNames';

type Figure = StoredFigureDocument;
type Layer = Figure['layers'][string];
type ColorScale = ContinuousColorScale | OrdinalColorScale;
type Encoding = string | VariableBinding;
type Position = Encoding | number;
type Selection = NonNullable<VariableBinding['select']>[string];
type AddedMark = 'points' | 'rule' | 'span' | 'trajectory';
/** The Problem of a member of the figure, at its path in the figure. */
type Reason = (path: readonly string[]) => string | undefined;

/** The label a value was chosen by, at its path in the figure, until the Service names it. */
interface Pick { readonly path: readonly string[]; readonly value: JsonValue; readonly label: string }
const samePlace = (pick: Pick, path: readonly string[], value: JsonValue) =>
  JSON.stringify([pick.path, pick.value]) === JSON.stringify([path, value]);

/** How a layer's pickers show what they store, and the choices made in them. */
interface Names {
  readonly bound: BindingStatus;
  readonly scales: PartNames;
  readonly panels: PartNames;
  readonly picks: readonly Pick[];
  pick(pick: Pick): void;
}

/** What a layer's fields hold of a choice that is not stored until the field it leads to is filled, by field. */
interface LayerDrafts {
  readonly held: Readonly<Record<string, JsonValue>>;
  hold(field: string, value: JsonValue | undefined): void;
}
/** The scale a layer is coloured by: one of the figure's, or a new one of a kind. */
type ScaleChoice = { readonly scale: string } | { readonly kind: ColorScale['kind'] };

const markGlyphs: Record<Layer['mark'], ReactNode> = {
  line: <ChartLine />, band: <ChartLine />, points: <ScatterChart />, rule: <Minus />, span: <RectangleHorizontal />,
  trajectory: <Spline />,
};
const addedMarks: readonly AddedMark[] = ['points', 'rule', 'span', 'trajectory'];
const axes: readonly FieldOption[] = [{ value: 'x', ...studioLabel('xAxis') }, { value: 'y', ...studioLabel('yAxis') }];
const palettes: Record<ColorScale['kind'], readonly string[]> = {
  continuous: ['viridis', 'cividis', 'plasma', 'turbo'],
  ordinal: ['category10', 'plotly', 'dark24'],
};
const dashNames = {
  solid: 'solidLine', dash: 'dashedLine', dot: 'dottedLine', dashdot: 'dashDotLine', longdash: 'longDashLine',
  longdashdot: 'longDashDotLine',
} satisfies Record<NonNullable<LineStyle['line_dash']>, StudioNameId>;

/** An edit of one member of a figure, addressed by its path in the figure. */
export type FigureMemberEdit =
  | { readonly op: 'replace'; readonly path: readonly string[]; readonly value: JsonValue }
  | { readonly op: 'remove'; readonly path: readonly string[] }
  | { readonly op: 'order'; readonly path: readonly string[]; readonly order: readonly string[] };

/** A figure's edit: the label of its Undo entry and the member edits that make it. */
export type FigureEdit = (label: string, edits: readonly FigureMemberEdit[]) => void;

/** The figure's fields whose members are keyed, each written member by member. */
const keyedFields = ['layers', 'layout', 'color_scales'] as const;

/**
 * The member edits that turn `before` into `after`: a keyed collection's members each replaced or removed, and its order
 * written when the members both hold come in another order; any other field replaced or removed whole.
 */
export function figureEdits(before: Figure, after: Figure): FigureMemberEdit[] {
  const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);
  const fields = [...new Set([...Object.keys(before), ...Object.keys(after)])] as (keyof Figure)[];
  return fields.flatMap((field): FigureMemberEdit[] => {
    const was = before[field];
    const is = after[field];
    if (same(was, is)) return [];
    if (is === undefined) return [{ op: 'remove', path: [field] }];
    if (!(keyedFields as readonly string[]).includes(field) || was === undefined) {
      return [{ op: 'replace', path: [field], value: is as JsonValue }];
    }
    const old = was as Record<string, JsonValue>;
    const next = is as Record<string, JsonValue>;
    const kept = Object.keys(next).filter((key) => key in old);
    const moved = kept.join('\0') !== Object.keys(old).filter((key) => key in next).join('\0');
    return [
      ...Object.keys(old).filter((key) => !(key in next)).map((key): FigureMemberEdit => ({ op: 'remove', path: [field, key] })),
      ...Object.entries(next).filter(([key, value]) => !same(old[key], value))
        .map(([key, value]): FigureMemberEdit => ({ op: 'replace', path: [field, key], value })),
      ...moved ? [{ op: 'order' as const, path: [field], order: kept }] : [],
    ];
  });
}

/** What the inspector shows the fields of: a layer, a named colour scale, or a panel. */
type Part = { kind: 'layer' | 'scale' | 'panel'; name: string };
/** A tree row's name, or its loading state. */
const rowName = (part: PartNames[string] | undefined) => part ? { name: part.name } : { name: '', loading: <NameLoading /> };
const partId = ({ kind, name }: Part) => JSON.stringify([kind, name]);
const partOf = (id: string): Part => { const [kind, name] = JSON.parse(id) as [Part['kind'], string]; return { kind, name }; };

const variableOf = (encoding: Encoding) => typeof encoding === 'string' ? encoding : encoding.variable;
const selectOf = (encoding: Encoding | undefined) => encoding && typeof encoding === 'object' ? encoding.select ?? {} : {};
/** An encoding naming `variable`, keeping the selection a bound encoding makes. */
const renamed = (encoding: Encoding | undefined, variable: string): Encoding =>
  encoding && typeof encoding === 'object' ? { ...encoding, variable } : variable;
/** `encoding` with its selection of `dim` set to `value`, or cleared when `value` is undefined. */
function selecting(encoding: Encoding, dim: string, value: Selection | undefined): Encoding {
  const { [dim]: _, ...rest } = selectOf(encoding);
  const select = value === undefined ? rest : { ...rest, [dim]: value };
  return Object.keys(select).length ? { variable: variableOf(encoding), select } : variableOf(encoding);
}
const isIndex = (value: Selection | undefined): value is IndexSelection => typeof value === 'object' && value !== null;
const colorOf = (layer: Layer): ColorEncoding | undefined =>
  'x' in layer.encode ? layer.encode.color ?? undefined : undefined;
const isSpatial = (layer: Layer) => layer.mark === 'trajectory' && !!layer.encode.z;

/** A coordinate value typed as text: a number, a Boolean, or the text itself. */
function typedValue(text: string): string | number | boolean {
  if (text === 'true' || text === 'false') return text === 'true';
  const number = Number(text);
  return text && Number.isFinite(number) ? number : text;
}

/** How an encoding reads as an axis label: its field's label, and each coordinate it selects. */
function encodingLabel(encoding: Encoding, port: FigurePort | undefined, lists: ListedValues) {
  const variable = variableOf(encoding);
  const base = port?.fields[variable]?.label ?? variable;
  const select = Object.entries(selectOf(encoding)).map(([name, value]) => {
    const entry = port?.selection.find((choice) => choice.value === name);
    const listed = entry?.values.kind === 'listed' ? lists.label(entry.values, value) : undefined;
    return `${entry?.label ?? name} ${listed ?? (value !== null && typeof value === 'object' ? value.index : String(value))}`;
  });
  return [base, ...select].join(' · ');
}

/** `base` while no part of the figure is keyed by it, then the first free of `base-2`, `base-3`, …. */
function freeKey(base: string, taken: (key: string) => boolean) {
  let key = base;
  for (let number = 2; taken(key); number += 1) key = `${base}-${number}`;
  return key;
}

/** A new layer of `mark`, reading what the figure's first layer reads, so it draws before any of its fields is edited. */
function newLayer(mark: AddedMark, figure: Figure): Layer {
  const first = Object.values(figure.layers)[0];
  const place = { role: first?.role ?? figure.data[0], panel: first?.panel ?? Object.keys(figure.layout)[0] };
  if (mark === 'rule') return { ...place, mark, encode: { axis: 'y', at: 0 } };
  if (mark === 'span') return { ...place, mark, encode: { axis: 'x', start: 0, end: 1 } };
  const read = { ...first?.select && { select: first.select }, ...first?.group && { group: first.group } };
  const position = first && 'x' in first.encode ? { x: first.encode.x, y: first.encode.y } : { x: '', y: '' };
  if (mark === 'trajectory') return { ...place, ...read, mark, encode: position };
  const encode: StoredPointsLayer['encode'] = position;
  if (first?.mark === 'band') encode.error_y = { lower: first.encode.lower, upper: first.encode.upper };
  if (first?.mark === 'points' && first.encode.error_y) encode.error_y = first.encode.error_y;
  return { ...place, ...read, mark, encode };
}

/**
 * The figure's layers, named colour scales and panels as attachments: a row for each, the `+` row that adds a mark, a
 * colour scale or a data role, and the chosen row's fields. A layer's choices are the Service's for the data its role is
 * bound to.
 */
/** Adds a layer as one Undo entry, and gives the key the Service allocated it. */
export type AddFigureLayer = (label: string, layer: Layer) => Promise<string | undefined>;

export function FigureLayers({ figure, values, roles, port, lists, edit, addLayer, refusal, reason, bound, named }: {
  figure: Figure;
  /**
   * The figure's effective looks, as the Service reads its stored form. They are of the figure the catalog was read for,
   * so those of a layer or scale added since wait for the next read.
   */
  values: StudioAnalyzeFigureValues;
  /** The name of each data role of the reviewed figure, as the Service gives it. */
  roles: Readonly<Record<string, string>>;
  /** The fields and choices of the data a role is bound to, when its fields are known. */
  port: (role: string) => FigurePort | undefined;
  /** The lists of values the ports offer. */
  lists: ListedValues;
  edit?: FigureEdit;
  addLayer?: AddFigureLayer;
  /** Why the figure's last layer edit was refused. */
  refusal?: string;
  reason?: Reason;
  /** The Service's statuses of the figure's bindings, and its names of layers, scales and panels, that hold of `figure`. */
  bound: BindingStatus;
  named: { readonly layers: PartNames; readonly scales: PartNames; readonly panels: PartNames };
}) {
  const [chosen, setChosen] = useState<Part>();
  const [drafts, setDrafts] = useState<Readonly<Record<string, LayerDrafts['held']>>>({});
  /** The field the figure's last edit was made in, by its part and id. */
  const [edited, setEdited] = useState<string>();
  const [picks, setPicks] = useState<readonly Pick[]>([]);
  const names: Names = {
    bound, ...named, picks,
    pick: (next) => setPicks((current) => [...current.filter((pick) => !samePlace(pick, next.path, next.value)), next]),
  };
  useEffect(() => {
    if (picks.some(({ path, value }) => bound(path, value))) {
      setPicks(picks.filter(({ path, value }) => !bound(path, value)));
    }
  }, [picks, bound]);
  const scales = figure.color_scales ?? {};
  const layer = chosen?.kind === 'layer' ? figure.layers[chosen.name] : undefined;
  const scale = chosen?.kind === 'scale' ? scales[chosen.name] : undefined;
  const panel = chosen?.kind === 'panel' ? figure.layout[chosen.name] : undefined;
  const change = edit && ((label: string, next: Figure) => edit(label, figureEdits(figure, next)));
  const add = async (mark: AddedMark) => {
    setEdited(undefined);
    const key = await addLayer?.(studioName(mark), newLayer(mark, figure));
    if (key) setChosen({ kind: 'layer', name: key });
  };
  const addScale = () => {
    setEdited(undefined);
    const name = freeKey('scale', (name) => name in scales);
    change?.(studioName('colorScale'), { ...figure, color_scales: { ...scales, [name]: { kind: 'continuous' } } });
    setChosen({ kind: 'scale', name });
  };
  const addRole = () => {
    setEdited(undefined);
    const role = freeKey(`data-${figure.data.length + 1}`, (name) => figure.data.includes(name));
    change?.(studioName('dataRole'), { ...figure, data: [...figure.data, role] });
  };
  const remove = ({ kind, name }: Part) => {
    setEdited(undefined);
    if (kind === 'layer') {
      setDrafts(({ [name]: _, ...kept }) => kept);
      const { [name]: _, ...rest } = figure.layers;
      change?.(studioName('remove'), { ...figure, layers: rest });
    }
    if (kind === 'scale') {
      const { [name]: _, ...rest } = scales;
      change?.(studioName('remove'), { ...figure, color_scales: rest });
    }
  };
  const removable = ({ kind, name }: Part) => kind === 'layer' ? Object.keys(figure.layers).length > 1
    : kind === 'scale' && !Object.values(figure.layers).some((item) => colorOf(item)?.scale === name);
  const layerValues = chosen?.kind === 'layer' ? values.layers[chosen.name] : undefined;
  const scaleValues = chosen?.kind === 'scale' ? values.color_scales[chosen.name] : undefined;
  const layerDrafts = (name: string): LayerDrafts => ({
    held: drafts[name] ?? {},
    hold: (field, value) => setDrafts((current) => {
      const { [field]: _, ...rest } = current[name] ?? {};
      return { ...current, [name]: value === undefined ? rest : { ...rest, [field]: value } };
    }),
  });
  const addable = edit && layer && chosen ? selectable(layer, port(layer.role), layerDrafts(chosen.name)).addable : [];
  const shownFields = layer && chosen
    ? layerFields(figure, chosen.name, layer, layerValues, roles, port(layer.role), lists, layerDrafts(chosen.name), names, change, reason)
    : scale && scaleValues && chosen ? scaleFields(figure, chosen.name, scale, scaleValues, change)
      : panel && chosen ? panelFields(figure, chosen.name, panel, change) : [];
  const fieldId = ({ id }: FieldModel) => JSON.stringify([chosen && partId(chosen), id]);
  const refused = refusal ? shownFields.find((model) => fieldId(model) === edited) : undefined;
  return <>
    <Tree aria-label={studioName('layers')} selected={chosen && (layer || scale || panel) ? [partId(chosen)] : []}
      nodes={[
        ...Object.entries(figure.layers).map(([key, item]) => ({
          id: partId({ kind: 'layer', name: key }), ...rowName(named.layers[key]), glyph: markGlyphs[item.mark],
          detail: <StudioName id={item.mark} />,
        })),
        ...Object.keys(scales).map((key) => ({
          id: partId({ kind: 'scale', name: key }), ...rowName(named.scales[key]), glyph: <Palette />, detail: <StudioName id="colorScale" />,
        })),
        ...Object.keys(figure.layout).map((key) => ({
          id: partId({ kind: 'panel', name: key }), ...rowName(named.panels[key]), glyph: <LayoutPanelTop />, detail: <StudioName id="panel" />,
        })),
      ]}
      onSelectedChange={(ids) => { const id = ids.at(-1); setChosen(id === undefined ? undefined : partOf(id)); }}
      menu={edit ? (node) => removable(partOf(node.id))
        ? <MenuItem onClick={() => remove(partOf(node.id))}><StudioName id="remove" /></MenuItem> : undefined : undefined} />
    {edit && <InspectorAddRow {...studioLabel('addMark')}>
      {addedMarks.map((mark) => <MenuItem key={mark} glyph={markGlyphs[mark]} onClick={() => void add(mark)}>
        <StudioName id={mark} />
      </MenuItem>)}
      <MenuItem glyph={<Palette />} onClick={addScale}><StudioName id="colorScale" /></MenuItem>
      <MenuItem glyph={<Database />} onClick={addRole}><StudioName id="dataRole" /></MenuItem>
    </InspectorAddRow>}
    {refusal && !refused && <p role="alert">{refusal}</p>}
    {shownFields.length > 0 && <div className="grid min-w-0 gap-1 pt-1">
      {shownFields.map((model) => {
        const { commit } = model;
        return <ValueField key={JSON.stringify([fieldId(model), model.value])} model={{
          ...model, reason: model === refused ? refusal : model.reason,
          commit: commit && ((edit) => {
            setEdited(fieldId(model));
            return commit(edit);
          }),
        }} />;
      })}
    </div>}
    {chosen && addable.length > 0 && <InspectorAddRow {...studioLabel('addSelection')}>
      {addable.map(({ value, label }) => <MenuItem key={value} onClick={() => layerDrafts(chosen.name).hold(`select.${value}`, true)}>
        {label}
      </MenuItem>)}
    </InspectorAddRow>}
  </>;
}

type Change = (label: string, figure: Figure) => void;

function fieldMaker(change: Change | undefined) {
  return (id: StudioNameId | { id: string; label: string; help?: HelpId }, type: FieldModel['type'], value: JsonValue | undefined,
    next?: (value: JsonValue) => Figure | string) => {
    const { id: key, label, help } = typeof id === 'string' ? { id, ...studioLabel(id) } : id;
    return rawField({
      id: key, label, help, type, value,
      change: change && next && ((value) => {
        const result = next(value);
        if (typeof result === 'string') return result;
        change(label, result);
        return undefined;
      }),
    });
  };
}

/** A coordinate's label, by its stored selection's status when there is one, or that the data has no such coordinate. */
const coordinateLabel = (port: FigurePort | undefined, name: string, status?: StudioFigureBinding) =>
  status?.coordinate?.kind === 'named' ? status.coordinate.label : status?.coordinate ? studioName('absent') : [...port?.selection ?? [], ...port?.index_selection ?? []].find(({ value }) => value === name)?.label
    ?? port?.fields[name]?.label ?? studioName('absent');

/** The coordinates a layer's fields show a selection of, and those a selection can be added of. */
function selectable(layer: Layer, port: FigurePort | undefined, drafts: LayerDrafts) {
  const listed = port?.selection.filter(({ values }) => values.kind === 'listed') ?? [];
  const choices = [...listed, ...port?.index_selection.filter(({ value }) => !listed.some((choice) => choice.value === value)) ?? []]
    .map(({ value, label }) => ({ value: String(value), label }));
  const stored = Object.keys(layer.select ?? {});
  const absent = choices.filter(({ value }) => !stored.includes(value));
  const [started, addable] = [true, false].map((held) =>
    absent.filter(({ value }) => (drafts.held[`select.${value}`] !== undefined) === held));
  return { shown: [...stored, ...started.map(({ value }) => value)], addable };
}

const text = (value: JsonValue) => String(value).trim() || null;
const none = () => studioName('noneChoice');
/** The choice of a number where a field may be chosen: no field's name, which is text. */
const numberChoice = 0;

/** The named ones of a figure's scales or panels. */
const namedOptions = (names: PartNames, keys: readonly string[]): FieldOption[] =>
  keys.flatMap((key) => names[key] ? [{ value: key, label: names[key].name }] : []);
/** `model`, a picker of scales or panels, whose stored one is loading until the Service names it. */
const partPicker = (names: PartNames, model: FieldModel, keyOf: (value: JsonValue) => string | undefined): FieldModel => ({
  ...model,
  storedChoice: (value) => {
    const key = keyOf(value);
    return key === undefined ? undefined : names[key] ? { kind: 'named', label: names[key].name } : { kind: 'loading' };
  },
});

function layerFields(figure: Figure, key: string, layer: Layer, own: StudioFigureLayerValues | undefined,
  roles: Readonly<Record<string, string>>, port: FigurePort | undefined, lists: ListedValues, drafts: LayerDrafts, names: Names,
  change?: Change, reason?: Reason): FieldModel[] {
  const field = fieldMaker(change);
  /** The Problem at `path` in the layer, or of the value stored there. */
  const problemAt = (path: readonly string[], held?: JsonValue, place = path) => {
    const status = held === undefined ? undefined : names.bound(['layers', key, ...path], held);
    const details = [status, status?.coordinate].flatMap((part) => part?.kind === 'problem' ? [part.detail] : []);
    return reason?.(['layers', key, ...place]) ?? ([...new Set(details)].join('\n') || undefined);
  };
  /** `model`, a typed field of the value stored at `path`, with its Problem. */
  const at = (path: readonly string[], model: FieldModel, held?: JsonValue): FieldModel =>
    ({ ...model, reason: problemAt(path, held) ?? model.reason });
  const replaced = (next: Layer, document: Figure = figure): Figure => labelled(figure, layer, port, lists,
    { ...document, layers: { ...document.layers, [key]: next } });
  const panels = Object.keys(figure.layout);
  /**
   * `model`, a picker of the `held` values stored at `path`, as the Service names them and with their Problems, each at
   * its own `place`. A value just chosen is shown by its choice until the Service names it.
   */
  const picker = (path: readonly string[], model: FieldModel, held: readonly JsonValue[], place = (_: JsonValue) => path): FieldModel => {
    const { commit, type } = model;
    const full = ['layers', key, ...path];
    const holds = (value: JsonValue) => held.some((item) => JSON.stringify(item) === JSON.stringify(value));
    const problems = [problemAt(path), ...held.map((value) => problemAt(path, value, place(value)))].filter(Boolean);
    return {
      ...model,
      reason: [...new Set(problems)].join('\n') || model.reason,
      storedChoice: (value): StoredChoice | undefined => {
        if (!holds(value)) return undefined;
        const status = names.bound(full, value);
        if (status?.kind === 'named') return status;
        if (status) return { kind: status.kind === 'at_run' ? 'unnamed' : 'refused' };
        const picked = names.picks.find((pick) => samePlace(pick, full, value));
        return picked ? { kind: 'named', label: picked.label } : { kind: 'loading' };
      },
      commit: commit && ((edit) => {
        if (edit.kind === 'set' && 'options' in type) {
          for (const value of Array.isArray(edit.value) ? edit.value : [edit.value]) {
            const label = type.options.find((option) => JSON.stringify(option.value) === JSON.stringify(value))?.label
              ?? ('served' in type ? type.served?.label(value) : undefined);
            if (label !== undefined && !holds(value)) names.pick({ path: full, value, label });
          }
        }
        return commit(edit);
      }),
    };
  };
  /** A picker of the one value stored at `path`. */
  const one = (path: readonly string[], model: FieldModel, held: JsonValue | undefined) =>
    picker(path, model, held === undefined ? [] : [held]);
  /** The Service's choices, each storing its value, or none. */
  const orNone = (choices: readonly FieldOption[]) =>
    ({ kind: 'choice' as const, options: [{ value: none(), label: none() }, ...choices] });
  const listedOrNone = (values: CoordinateChoice['values'] | undefined) => values?.kind === 'listed'
    ? { kind: 'choice' as const, ...lists.options(values, [{ value: none(), label: none() }]) } : orNone([]);
  const positions = port?.position ?? [];
  const common: FieldModel[] = [
    ...panels.length > 1 ? [partPicker(names.panels, field('panel', { kind: 'choice', options: namedOptions(names.panels, panels) }, layer.panel,
      (panel) => replaced({ ...layer, panel: String(panel) })), String)] : [],
    ...figure.data.length > 1 ? [field('markData', {
      kind: 'choice' as const, options: figure.data.filter((role) => role in roles).map((role) => ({ value: role, label: roles[role] })),
    }, layer.role,
      (role) => replaced({ ...layer, role: String(role) }))] : [],
  ];
  /** A selection by position: a whole number from zero, or none when it is cleared. */
  const positioned = (title: { id: string; label: string }, selected: Selection | undefined, set: (value: Selection | undefined) => Figure) =>
    field(title, { kind: 'string' }, isIndex(selected) ? selected.index : undefined, (entered) => {
      const typed = String(entered).trim();
      if (!typed) return set(undefined);
      const index = Number(typed);
      return Number.isInteger(index) && index >= 0 ? set({ index }) : studioReason('takesInteger', title.label);
    });
  /** Each selection the layer stores, and each added to it that waits for its value. */
  const chosen = selectable(layer, port, drafts).shown.map((name) => {
    const { [name]: selected, ...rest } = layer.select ?? {};
    const entry = port?.selection.find((choice) => choice.value === name);
    const label = coordinateLabel(port, name, selected === undefined ? undefined : names.bound(['layers', key, 'select', name], selected));
    const set = (value: Selection | undefined) => {
      drafts.hold(`select.${name}`, undefined);
      const select = value === undefined ? rest : { ...layer.select, [name]: value };
      const { select: _, ...unselected } = layer;
      return replaced((Object.keys(select).length ? { ...layer, select } : unselected) as Layer);
    };
    const title = { id: `select.${name}`, label };
    const listed = entry?.values.kind === 'listed' && entry.values.count > 0;
    return isIndex(selected) || selected === undefined && !listed ? at(['select', name], positioned(title, selected, set), selected)
      : one(['select', name], field(title, listedOrNone(entry?.values), selected, (value) => set(value === none() ? undefined : value as Selection)), selected);
  });
  /** The dimensions a layer's group and selection fix, by naming them or, for a stack's member, all it is stacked along. */
  const named = [...Object.keys(layer.select ?? {}), ...layer.group ?? []];
  const fixed = new Set([
    ...Object.entries(port?.dimensions ?? {}).flatMap(([dim, name]) => named.includes(name) ? [dim] : []),
    ...named.flatMap((name) => port?.fields[name]?.stack_kind === 'member' ? port.fields[name].dims : []),
  ]);
  /** A channel's selection of one coordinate: a listed value, or a number known only at run, typed. */
  const selection = (id: StudioNameId, path: readonly string[], { value: name, values }: CoordinateChoice,
    selected: Selection | undefined, set: (value: Selection | undefined) => Figure) => {
    const label = coordinateLabel(port, name, selected === undefined ? undefined : names.bound(['layers', key, ...path, 'select', name], selected));
    const titled = (text: string) => ({ id: `${id}.${name}`, label: studioParameterLabel(studioName(id), text), help: id });
    const place = [...path, 'select', name];
    if (isIndex(selected)) return at(place, positioned(titled(label), selected, set), selected);
    if (values.kind === 'listed' || values.dtype === 'id' || values.dtype === 'boolean') {
      return one(place, field(titled(label), listedOrNone(values), selected ?? none(),
        (entered) => set(entered === none() ? undefined : entered as Selection)), selected);
    }
    const title = titled(values.units ? studioFormat('withUnit', { name: label, unit: values.units }) : label);
    return at(place, field(title, { kind: 'string' }, selected ?? undefined, (entered) => {
      const typed = String(entered).trim();
      const number = Number(typed);
      if (!typed) return set(undefined);
      if (!Number.isFinite(number)) return studioReason('takesNumber', title.label);
      return values.dtype === 'integer' && !Number.isInteger(number) ? studioReason('takesInteger', title.label) : set(number);
    }), selected);
  };
  /** A channel's selection along each dimension of its field that the layer does not fix and that is not trial time. */
  const selections = (id: StudioNameId, path: readonly string[], value: Encoding | undefined, set: (encoding: Encoding) => Layer) => {
    if (!port || !value) return [];
    const stored = selectOf(value);
    const free = (port.fields[variableOf(value)]?.dims ?? []).filter((dim) => !fixed.has(dim)).map((dim) => port.dimensions[dim])
      .filter((name) => !port.fields[name]?.trial_time && port.selection.some((choice) => choice.value === name));
    return [...new Set([...free, ...Object.keys(stored)])].map((name) => selection(
      id, path, port.selection.find((choice) => choice.value === name)
        ?? { value: name, label: coordinateLabel(port, name), values: { kind: 'at_run', dtype: 'id' } },
      stored[name], (next) => replaced(set(selecting(value, name, next))),
    ));
  };
  const grouped = layer.group ?? [];
  const group = picker(['group'], field('groupBy', { kind: 'choices', options: port?.group ?? [] }, grouped,
    (value) => replaced({ ...layer, group: value as string[] })), grouped, (name) => ['group', String(grouped.indexOf(name as string))]);
  const style = layer.style ?? {};
  const color = colorOf(layer);
  const label = field('label', { kind: 'string' }, style.label ?? undefined,
    (label) => replaced({ ...layer, style: { ...style, label: text(label) } } as Layer));
  const fixedColor = field('color', { kind: 'string' }, style.color ?? undefined,
    (value) => replaced({ ...layer, style: { ...style, color: text(value) } } as Layer));
  const looks: FieldModel[] = [label, ...color ? [] : [fixedColor]];
  /** A number or a field: the picker of which, and the number while it is one. A number newly chosen is stored once typed. */
  const position = (id: 'at' | 'start' | 'end', name: StudioNameId, value: Position, set: (position: Position) => Layer): FieldModel[] => {
    const held = typeof value === 'number' ? undefined : variableOf(value);
    const typed = held === undefined || drafts.held[id] !== undefined;
    const source = rawField({
      id, ...studioLabel(name), value: typed ? numberChoice : held,
      type: { kind: 'choice', options: [{ value: numberChoice, ...studioLabel('value') }, ...positions] },
      change: change && ((entered) => {
        const number = entered === numberChoice;
        drafts.hold(id, number && held !== undefined ? numberChoice : undefined);
        if (!number && entered !== held) {
          change(studioName(name), replaced(set(renamed(typeof value === 'number' ? undefined : value, String(entered)))));
        }
      }),
    });
    return [one(['encode', id], source, typed ? undefined : held), ...typed ? [field(
      { id: `${id}.value`, label: studioParameterLabel(studioName(name), studioName('value')), help: name }, { kind: 'number' },
      typeof value === 'number' ? value : undefined, (entered) => {
        drafts.hold(id, undefined);
        return replaced(set(Number(entered)));
      },
    )] : [], ...typeof value === 'number' ? [] : selections(name, ['encode', id], value, set)];
  };
  const axis = (encode: StoredRuleLayer['encode'] | StoredSpanLayer['encode']) =>
    field('axis', { kind: 'choice', options: axes }, encode.axis,
      (value) => replaced({ ...layer, encode: { ...encode, axis: value } } as Layer));
  if (layer.mark === 'rule') {
    const { encode } = layer;
    return [...common, ...chosen, group, axis(encode),
      ...position('at', 'markAt', encode.at, (at) => ({ ...layer, encode: { ...encode, at } })), ...looks];
  }
  if (layer.mark === 'span') {
    const { encode } = layer;
    return [...common, ...chosen, group, axis(encode),
      ...position('start', 'markStart', encode.start, (start) => ({ ...layer, encode: { ...encode, start } })),
      ...position('end', 'markEnd', encode.end, (end) => ({ ...layer, encode: { ...encode, end } })),
      ...looks,
      ...own ? [field('fillAlpha', { kind: 'number' }, own.fill_alpha, (alpha) => {
        const value = Number(alpha);
        return value >= 0 && value <= 1 ? replaced({ ...layer, style: { ...layer.style, fill_alpha: value } })
          : studioReason('takesNumber', studioName('fillAlpha'));
      })] : []];
  }

  const encode = layer.encode;
  const withEncode = (next: Partial<typeof encode>) => ({ ...layer, encode: { ...encode, ...next } } as Layer);
  const channelSelections = (id: 'xAxis' | 'yAxis', key: 'x' | 'y') =>
    selections(id, ['encode', key], encode[key], (next) => withEncode({ [key]: next }));
  const channel = (id: 'xAxis' | 'yAxis', key: 'x' | 'y') => [
    one(['encode', key], field(id, { kind: 'choice', options: positions }, variableOf(encode[key]) || undefined,
      (value) => replaced(withEncode({ [key]: renamed(encode[key], String(value)) }))), variableOf(encode[key]) || undefined),
    ...channelSelections(id, key),
  ];
  /**
   * The scale that colours the layer, above the field it colours by, which the scale's kind offers. A scale chosen for a
   * layer with no colour is held until its field is chosen, since the layer stores both or neither.
   */
  const scales = figure.color_scales ?? {};
  const started = drafts.held.colorScale as ScaleChoice | undefined;
  const scaled: ScaleChoice | undefined = color ? { scale: color.scale }
    : started && 'scale' in started && !(started.scale in scales) ? undefined : started;
  const scaleKind = scaled && ('kind' in scaled ? scaled.kind : scales[scaled.scale]?.kind);
  /** The layer coloured by `by` on `choice`, which is added to the figure when it is new. */
  const colored = (by: Encoding, choice: ScaleChoice) => {
    const scale = 'scale' in choice ? choice.scale : freeKey('scale', (name) => name in scales);
    const { color: _, ...unfixed } = style;
    return replaced({ ...layer, ...style.color != null && { style: unfixed }, encode: { ...encode, color: { field: by, scale } } } as Layer,
      'kind' in choice ? { ...figure, color_scales: { ...scales, [scale]: { kind: choice.kind } } } : figure);
  };
  const colorScale = partPicker(names.scales, rawField({
    id: 'colorScale', ...studioLabel('colorScale'), value: (scaled as JsonValue | undefined) ?? none(),
    type: { kind: 'choice', options: [
      { value: none(), label: none() },
      ...namedOptions(names.scales, Object.keys(scales)).map(({ value, label }) => ({ value: { scale: value }, label })),
      { value: { kind: 'continuous' }, ...studioLabel('newContinuous') },
      { value: { kind: 'ordinal' }, ...studioLabel('newOrdinal') },
    ] },
    change: change && ((value) => {
      if (!color) return drafts.hold('colorScale', value === none() ? undefined : value);
      const { color: _, ...uncolored } = encode;
      change(studioName('colorScale'), value === none() ? replaced({ ...layer, encode: uncolored } as Layer)
        : colored(color.field, value as ScaleChoice));
    }),
  }), (value) => value !== null && typeof value === 'object' && 'scale' in value ? String(value.scale) : undefined);
  const coloring = [colorScale, ...scaled ? [one(['encode', 'color', 'field'], field('colorBy', {
    kind: 'choice', options: (scaleKind === 'continuous' ? port?.continuous_color : scaleKind && port?.ordinal_color) || [],
  }, color && variableOf(color.field), (value) => {
    drafts.hold('colorScale', undefined);
    return colored(renamed(color?.field, String(value)), scaled);
  }), color && variableOf(color.field)),
  ...color ? selections('colorBy', ['encode', 'color', 'field'], color.field, (next) => withEncode({ color: { ...color, field: next } })) : []] : []];
  const read = [...chosen, group, ...channel('xAxis', 'x'), ...channel('yAxis', 'y')];
  /** What a mark whose X and Y are not chosen here reads them by. */
  const readBy = [...chosen, group, ...channelSelections('xAxis', 'x'), ...channelSelections('yAxis', 'y')];
  /**
   * The line dash channel of a line or trajectory, bound to a coordinate in place of any fixed dash, and its looks with
   * the fixed dash beside the colour while no coordinate is bound.
   */
  const dashing = (encode: StoredLineLayer['encode'] | StoredTrajectoryLayer['encode']) => {
    const dash = encode.line_dash ?? undefined;
    const fixedDash = field('lineDash', {
      kind: 'choice', options: [{ value: none(), label: none() },
        ...Object.entries(dashNames).map(([value, name]) => ({ value, ...studioLabel(name) }))],
    }, style.line_dash ?? none(), (value) => {
      const { line_dash: _, ...rest } = style;
      return replaced({ ...layer, style: value === none() ? rest : { ...rest, line_dash: value } } as Layer);
    });
    const bound = one(['encode', 'line_dash'], field('dashBy', orNone(port?.line_dash ?? []), dash ? variableOf(dash) : none(), (value) => {
      const { line_dash: _, ...unbound } = encode;
      if (value === none()) return replaced({ ...layer, encode: unbound } as Layer);
      const { line_dash: _fixed, ...unfixed } = style;
      return replaced({
        ...layer, ...layer.style?.line_dash != null && { style: unfixed },
        encode: { ...unbound, line_dash: renamed(dash, String(value)) },
      } as Layer);
    }), dash && variableOf(dash));
    return [bound, ...selections('dashBy', ['encode', 'line_dash'], dash,
      (next) => ({ ...layer, encode: { ...encode, line_dash: next } }) as Layer), ...looks, ...dash ? [] : [fixedDash]];
  };
  if (layer.mark === 'points') {
    const { encode } = layer;
    const bounds = encode.error_y;
    const bound = (id: 'lower' | 'upper') => [one(['encode', 'error_y', id], field(id, orNone(positions),
      bounds ? variableOf(bounds[id]) : none(), (value) => {
        if (value === none()) {
          const { error_y: _, ...rest } = encode;
          return replaced({ ...layer, encode: rest });
        }
        const variable = String(value);
        const next = bounds ? { ...bounds, [id]: renamed(bounds[id], variable) } : { lower: variable, upper: variable };
        return replaced({ ...layer, encode: { ...encode, error_y: next } });
      }), bounds && variableOf(bounds[id])), ...bounds ? selections(id, ['encode', 'error_y', id], bounds[id],
        (next) => ({ ...layer, encode: { ...encode, error_y: { ...bounds, [id]: next } } })) : []];
    return [...common, ...read, ...bound('lower'), ...bound('upper'), ...coloring, ...looks,
      field('markerSize', { kind: 'number' }, layer.style?.marker_size ?? undefined, (size) => {
        const value = Number(size);
        return value > 0 ? replaced({ ...layer, style: { ...style, marker_size: value } })
          : studioReason('takesPositive', studioName('markerSize'));
      })];
  }
  if (layer.mark === 'trajectory') {
    const { encode } = layer;
    const z = encode.z ?? undefined;
    const setZ = (next: Encoding | undefined) => {
      const { z: _, ...planar } = encode;
      return replaced({ ...layer, encode: next ? { ...planar, z: next } : planar });
    };
    return [...common, ...read,
      one(['encode', 'z'], field('zAxis', orNone(positions), z ? variableOf(z) : none(),
        (value) => setZ(value === none() ? undefined : renamed(z, String(value)))), z && variableOf(z)),
      ...selections('zAxis', ['encode', 'z'], z, (next) => ({ ...layer, encode: { ...encode, z: next } })),
      ...coloring, ...dashing(encode)];
  }
  if (layer.mark === 'line') return [...common, ...readBy, ...coloring, ...dashing(layer.encode)];
  const band = layer.encode;
  const edge = (id: 'lower' | 'upper') => selections(id, ['encode', id], band[id], (next) => ({ ...layer, encode: { ...band, [id]: next } }));
  return [...common, ...readBy, ...edge('lower'), ...edge('upper'), ...coloring, ...looks];
}

const spatialAxes = ['x', 'y', 'z'] as const;

/**
 * `after` with the axis labels of `layer`'s panel kept to its encodings while the panel is 3D: a panel that becomes 3D
 * is labelled by the fields its trajectory reads, a label that is still the label of the encoding it was taken from
 * follows the encoding, and a panel that stops being 3D loses its z axis.
 */
function labelled(before: Figure, layer: Layer, port: FigurePort | undefined, lists: ListedValues, after: Figure): Figure {
  const spatialIn = (document: Figure) => Object.values(document.layers)
    .find((item) => item.panel === layer.panel && isSpatial(item)) as StoredTrajectoryLayer | undefined;
  const was = spatialIn(before);
  const is = spatialIn(after);
  const panel = after.layout[layer.panel];
  if (!panel || (!was && !is)) return after;
  const labels = panel.axes_labels ?? {};
  const label = (trajectory: StoredTrajectoryLayer, axis: typeof spatialAxes[number]) => {
    const encoding = trajectory.encode[axis];
    return encoding ? encodingLabel(encoding, port, lists) : null;
  };
  const next: StoredFigurePanel = !is ? { ...panel, axes_labels: { ...labels, z: null }, z_axis: null }
    : { ...panel, axes_labels: Object.fromEntries(spatialAxes.map((axis) =>
      [axis, !was || labels[axis] == null || labels[axis] === label(was, axis) ? label(is, axis) : labels[axis]])) };
  return { ...after, layout: { ...after.layout, [layer.panel]: next } };
}

function scaleFields(figure: Figure, name: string, scale: ColorScale, own: StudioFigureColorScaleValues, change?: Change): FieldModel[] {
  const field = fieldMaker(change);
  const set = (next: ColorScale): Figure => ({ ...figure, color_scales: { ...figure.color_scales, [name]: next } });
  const choices = (values: readonly string[]) => ({ kind: 'choice' as const, options: values.map((value) => ({ value, label: value })) });
  const domainText = scale.domain?.map(String).join(', ');
  return [
    field('kind', choices(['continuous', 'ordinal']), scale.kind,
      (kind) => kind === scale.kind ? set(scale)
        : set({ kind: kind as ColorScale['kind'], ...scale.title && { title: scale.title }, ...scale.legend !== undefined && { legend: scale.legend } })),
    field('palette', choices(palettes[scale.kind]), own.palette,
      (palette) => set({ ...scale, palette } as ColorScale)),
    field('domain', { kind: 'string' }, domainText, (entered) => {
      const parts = String(entered).split(',').map((part) => part.trim()).filter(Boolean);
      if (!parts.length) return set({ ...scale, domain: null });
      if (scale.kind === 'ordinal') {
        const values = parts.map(typedValue);
        return new Set(values.map((value) => JSON.stringify(value))).size === values.length
          ? set({ ...scale, domain: values }) : studioReason('takesDistinct', studioName('domain'));
      }
      const [low, high] = parts.map(Number);
      return parts.length === 2 && Number.isFinite(low) && Number.isFinite(high) && low < high
        ? set({ ...scale, domain: [low, high] }) : studioReason('takesIncreasingPair', studioName('domain'));
    }),
    field('title', { kind: 'string' }, scale.title ?? undefined, (title) => set({ ...scale, title: text(title) })),
    field('legend', { kind: 'boolean' }, own.legend, (legend) => set({ ...scale, legend: legend === true })),
  ];
}

function panelFields(figure: Figure, key: string, panel: StoredFigurePanel, change?: Change): FieldModel[] {
  const field = fieldMaker(change);
  const set = (next: StoredFigurePanel): Figure => ({ ...figure, layout: { ...figure.layout, [key]: next } });
  const labels = panel.axes_labels ?? {};
  const spatial = Object.values(figure.layers).some((item) => item.panel === key && isSpatial(item));
  const axisLabel = (id: 'xAxis' | 'yAxis' | 'zAxis', key: 'x' | 'y' | 'z') =>
    field(id, { kind: 'string' }, labels[key] ?? undefined,
      (value) => set({ ...panel, axes_labels: { ...labels, [key]: text(value) } }));
  return [
    field('title', { kind: 'string' }, panel.title ?? undefined, (title) => set({ ...panel, title: text(title) })),
    axisLabel('xAxis', 'x'), axisLabel('yAxis', 'y'), ...spatial ? [axisLabel('zAxis', 'z')] : [],
  ];
}
