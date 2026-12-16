import type {
  JsonValue, OperationDefinition, StudioDirectSettingChoices as DirectSettingChoices, StudioListedValues, StudioRunValues,
} from '@/generated/studioContracts';
import { studioFormat, studioReason, type StudioNameId } from '@/components/activity/studioVocabulary';
import { studioLabel } from '@/help/StudioName';
import type { FieldModel, FieldOption, FieldRefusal } from '../fieldModel';
import { isWhole, type ListedValues } from './listedValues';
import { shownError } from '@/api/shownErrors';
import { setPartDraft, type PartDraft } from '../partDrafts';
import { constOf, fromJsonSchema, resolve, unionOf, type Schema } from './jsonSchema';
import { isRecord, rawField, type RawChange } from './raw';

/** How a setting names what its bound dataset or Model offers: the kind the operation declares for it. */
export type SettingChoiceKind = DirectSettingChoices['kind'];

const options = (choices: readonly { value: JsonValue; label: string }[]): FieldOption[] =>
  choices.map(({ value, label }) => ({ value, label }));

type CoordinateValues = StudioListedValues | StudioRunValues;

/** The lists of the catalog the choices are of, and whether it was read for the value the setting now holds. */
export interface SettingLists {
  readonly lists: ListedValues;
  readonly current: boolean;
}

/** `model`, a picker of `values`, where a held value no label is known of is loading until the catalog is read for it. */
const labelled = (model: FieldModel, values: StudioListedValues, { lists, current }: SettingLists): FieldModel => ({
  ...model,
  storedChoice: (value) => current || isWhole(values) || lists.label(values, value) !== undefined ? undefined : { kind: 'loading' },
});

/** The JSON schema that declares a setting, and the root whose `$defs` resolve it. */
export interface SettingSchema {
  readonly property: JsonValue;
  readonly root: JsonValue;
}

/**
 * A setting that names a variable, dimensions, coordinates or coordinate values of the dataset its operation reads, or
 * states or signals of its Model, offered only the Service's choices under their labels; `several` when the setting
 * holds a list of them. A setting whose input is not bound or planned, or whose choices depend on a setting not yet
 * chosen, offers none. A setting without a kind of its own is drawn by the settings declared within it (`nested`).
 */
export function settingChoiceField({ id, label, kind, several, choices, listed, nested, schema, value, change, reason }: {
  id: string; label: string; kind: SettingChoiceKind | undefined; several: boolean;
  choices: DirectSettingChoices | undefined;
  listed: SettingLists;
  /** The choices of a setting declared at a path within this one, such as one class's coordinate. */
  nested?: (path: readonly string[]) => DirectSettingChoices | undefined;
  schema: SettingSchema; value: JsonValue | undefined; change?: RawChange;
  /** The Problem of a part of the setting's value, at its path within it: its class, where it has one, then its name. */
  reason?: (part: readonly string[]) => string | undefined;
}): FieldModel {
  if (kind === undefined || kind === 'coordinate_value') {
    return coordinateValueField(id, label, choices, listed, nested ?? (() => undefined), schema, value, change, reason);
  }
  if (kind === 'coordinate_values') {
    const values = choices?.kind === 'coordinate_values' && choices.values.kind === 'listed' ? choices.values : undefined;
    const field = rawField({ id, label, value, change, type: { kind: 'choices', ...values ? listed.lists.options(values) : { options: [] } } });
    return values ? labelled(field, values, listed) : field;
  }
  const offered = choices && 'choices' in choices ? options(choices.choices) : [];
  return rawField({ id, label, value, change, type: { kind: several ? 'choices' : 'choice', options: offered } });
}

/** Numbers typed as a list, separated by commas or spaces; none when any is not a number or none is typed. */
function typedNumbers(text: string): number[] | undefined {
  const parts = text.split(/[\s,]+/).filter(Boolean);
  const numbers = parts.map(Number);
  return parts.length && numbers.every(Number.isFinite) ? numbers : undefined;
}

type Held = Readonly<Record<string, JsonValue>>;
/** A coordinate a part may name, with its values where the part names them too. */
interface Coordinate { readonly value: JsonValue; readonly label: string; readonly values?: CoordinateValues }

const propertiesOf = (schema: Schema) => isRecord(schema.properties) ? schema.properties : {};

/** The coordinates a part offers: names alone, or names with each one's values. */
function coordinatesOf(choices: DirectSettingChoices | undefined): readonly Coordinate[] {
  if (choices?.kind === 'coordinate_value') return choices.coordinates;
  return choices && 'choices' in choices ? choices.choices : [];
}

/**
 * The field of one or several values of a coordinate: its listed values offered, an integer or real known only at
 * run typed with its units, an id known only at run offered nothing.
 */
function valuesField(id: string, name: Extract<StudioNameId, 'value' | 'values'>, several: boolean, values: CoordinateValues | undefined,
  listed: SettingLists, held: JsonValue | undefined, put: ((next: JsonValue) => ReturnType<RawChange>) | undefined): FieldModel {
  const { label, help } = studioLabel(name);
  if (values?.kind === 'listed') {
    return labelled(rawField({
      id, label, help, value: held, change: put, type: { kind: several ? 'choices' : 'choice', ...listed.lists.options(values) },
    }), values, listed);
  }
  const typed = values?.dtype === 'integer' ? 'integer' : values?.dtype === 'real' ? 'number' : undefined;
  if (!typed) return rawField({ id, label, help, value: held, type: { kind: several ? 'choices' : 'choice', options: [] } });
  const named = values?.units ? studioFormat('withUnit', { name: label, unit: values.units }) : label;
  if (!several) return rawField({ id, label: named, help, value: held, change: put, type: { kind: typed } });
  const field = rawField({
    id, label: named, help, value: held, type: { kind: 'string' },
    change: put && ((text) => {
      const numbers = typedNumbers(String(text));
      if (!numbers) return studioReason('takesNumber', label);
      if (typed === 'integer' && !numbers.every(Number.isInteger)) return studioReason('takesInteger', label);
      return put(numbers);
    }),
  });
  return { ...field, text: Array.isArray(held) ? held.join(', ') : '' };
}

/**
 * A coordinate and one of its values (`value`) or several (`values`), beside any plain values the setting also holds;
 * or, for a setting that is one of several tagged classes, a choice of class whose parts are the chosen class's, each
 * class's coordinate offering its own choices. A newly chosen coordinate is held as a draft until its values are
 * chosen, since the setting holds both or neither. A newly chosen class starts from the held coordinate and values
 * where its choices offer them, else from the first offered, and is held as a draft while that leaves it incomplete.
 */
function coordinateValueField(id: string, label: string, choices: DirectSettingChoices | undefined,
  listed: SettingLists, nested: (path: readonly string[]) => DirectSettingChoices | undefined, schema: SettingSchema,
  value: JsonValue | undefined, change: RawChange | undefined,
  reason?: (part: readonly string[]) => string | undefined): FieldModel {
  const declared = resolve(schema.property, schema.root);
  const union = unionOf(declared, schema.root);
  const current: Held = isRecord(value) ? value : {};
  /** A part's path within the setting: the class whose tag is `key`, where the setting has classes, then its name. */
  const pathOf = (key: JsonValue | undefined, part: string) => union?.name ? [String(key), part] : [part];
  const offeredIn = (key: JsonValue | undefined) => coordinatesOf(nested(pathOf(key, 'coordinate')) ?? choices);

  /** The parts of `member`, written into `base`: the held value, or a class held as a draft. */
  const parts = (member: Schema, draft: PartDraft | undefined, base: Held = current): FieldModel[] => {
    const classOf = union?.name ? constOf(member, union.name) : undefined;
    const coordinates = offeredIn(classOf);
    const drafted = draft?.kind === 'member';
    const shown = drafted ? draft.coordinate : base.coordinate;
    const values = coordinates.find((choice) => choice.value === shown)?.values;
    const paired = Object.keys(propertiesOf(member)).some((key) => key === 'value' || key === 'values');
    const write = (next: Held) => { setPartDraft(id, undefined); return change!({ ...base, ...next }); };
    /** A class is stored only with its coordinate, so its other parts wait for one. */
    const complete = !union?.name || !('coordinate' in propertiesOf(member)) || base.coordinate !== undefined;
    return Object.entries(propertiesOf(member)).flatMap(([key, nested]): FieldModel[] =>
      partFor(key, nested).map((field) => ({ ...field, reason: reason?.(pathOf(classOf, key)) ?? field.reason })));
    function partFor(key: string, nested: JsonValue): FieldModel[] {
      if (union?.name === key) return [];
      if (key === 'coordinate') {
        return [rawField({
          id: `${id}.coordinate`, ...studioLabel('field'), value: shown,
          type: { kind: 'choice', options: options(coordinates) },
          change: change && ((next) => paired
            ? setPartDraft(id, next === base.coordinate ? undefined
              : { kind: 'member', class: drafted ? draft.class : undefined, coordinate: next })
            : write({ coordinate: next })),
        })];
      }
      if (key === 'value' || key === 'values') {
        const put = values && change && ((next: JsonValue) => write({ coordinate: shown ?? null, [key]: next }));
        return [valuesField(`${id}.${key}`, key, key === 'values', values, listed, drafted ? undefined : base[key], put)];
      }
      const field = fromJsonSchema(key, nested, base[key], {
        root: schema.root, write: complete && change ? ((_, next) => write({ [key]: next })) : undefined,
      });
      return [{ ...field, id: `${id}.${key}` }];
    }
  };

  if (!union?.name) {
    const group = (draft?: PartDraft) => rawField({ id, label, value, change, type: { kind: 'group' }, parts: parts(declared, draft) });
    return { ...group(), asDrafted: group };
  }
  const tag = union.name;
  const memberOf = (key: JsonValue | undefined) => union.members.find((member) => constOf(member, tag) === key);
  /**
   * Choose the class `key`, holding the held coordinate and values where it offers them, else the first offered;
   * drafted when it offers no coordinate, or no listed value to start from.
   */
  const choose = async (key: JsonValue): Promise<FieldRefusal | undefined> => {
    const write = async (next: JsonValue) => await change!(next) || undefined;
    setPartDraft(id, undefined);
    if (key === current[tag]) return undefined;
    const named = propertiesOf(memberOf(key) ?? {});
    if (!('coordinate' in named)) return write({ [tag]: key });
    const paired = 'values' in named ? 'values' : 'value' in named ? 'value' : undefined;
    const coordinates = offeredIn(key);
    const fits = (choice: Coordinate) => !paired || choice.values?.kind === 'listed' && choice.values.count > 0;
    const held = coordinates.find((choice) => choice.value === current.coordinate);
    const coordinate = held && fits(held) ? held : coordinates.find(fits);
    if (!coordinate) {
      setPartDraft(id, { kind: 'member', class: key, coordinate: (held ?? coordinates[0])?.value });
      return undefined;
    }
    const at = { [tag]: key, coordinate: coordinate.value };
    if (!paired) return write(at);
    if (coordinate === held && current[paired] !== undefined) return write({ ...at, [paired]: current[paired] });
    let start: JsonValue;
    try { start = (await listed.lists.first(coordinate.values as StudioListedValues))!.value; }
    catch (cause) { return shownError(cause); }
    return write({ ...at, [paired]: paired === 'values' ? [start] : start });
  };
  const classed = (draft?: PartDraft): FieldModel => {
    const started = draft?.kind === 'member' ? draft.class : undefined;
    const key = started ?? current[tag];
    const member = memberOf(key);
    return rawField({
      id, label, value: member ? key : undefined,
      type: { kind: 'class', options: union.members.map((option) => {
        const value = constOf(option, tag);
        return { value, label: typeof option.title === 'string' ? option.title : String(value) };
      }) },
      parts: member ? parts(member, draft, started === undefined ? current : { [tag]: started }) : [],
      change: change && choose,
    });
  };
  return { ...classed(), asDrafted: classed };
}

/** The kind of each setting an operation's inputs declare as naming what the bound dataset or Model offers. */
export function declaredSettingKinds(inputs: OperationDefinition['inputs']): Record<string, SettingChoiceKind> {
  const kinds: Record<string, SettingChoiceKind> = {};
  for (const port of Object.values(inputs)) {
    if (!('schema_ids' in port)) {
      const model = 'selectors' in port ? port.selectors ?? {} : {};
      Object.assign(kinds, model);
      continue;
    }
    for (const setting of Object.keys(port.selected_variables ?? {})) kinds[setting] = 'variable';
    if (typeof port.takes === 'object') kinds[port.takes.parameter] = 'dimensions';
    for (const [setting, selector] of Object.entries(port.selectors ?? {})) {
      kinds[setting] = typeof selector === 'string' ? selector : 'selector' in selector ? selector.selector : 'coordinate_values';
    }
  }
  return kinds;
}
