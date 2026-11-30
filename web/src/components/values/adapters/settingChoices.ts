import type {
  JsonValue, OperationDefinition, StudioDirectSettingChoices, StudioListedValues, StudioRunValues, StudioSettingChoices,
} from '@/generated/studioContracts';
import { studioName, studioReason } from '@/components/activity/studioVocabulary';
import type { FieldModel, FieldOption } from '../fieldModel';
import { setPartDraft, type PartDraft } from '../partDrafts';
import { constOf, fromJsonSchema, resolve, unionOf, type Schema } from './jsonSchema';
import { isRecord, rawField, type RawChange } from './raw';

/** How a setting names what its bound dataset or Model offers: the kind the operation declares for it. */
export type SettingChoiceKind = StudioDirectSettingChoices['kind'];

const options = (choices: readonly { value: JsonValue; label: string }[]): FieldOption[] =>
  choices.map(({ value, label }) => ({ value, label }));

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
export function settingChoiceField({ id, label, kind, several, choices, nested, schema, value, change, reason }: {
  id: string; label: string; kind: SettingChoiceKind | undefined; several: boolean;
  choices: StudioDirectSettingChoices | undefined;
  /** The choices of a setting declared at a path within this one, such as one class's coordinate. */
  nested?: (path: readonly string[]) => StudioDirectSettingChoices | undefined;
  schema: SettingSchema; value: JsonValue | undefined; change?: RawChange;
  /** The Problem of a part of the setting's value, at its path within the value. */
  reason?: (part: readonly string[]) => string | undefined;
}): FieldModel {
  if (kind === undefined || kind === 'coordinate_value') {
    return coordinateValueField(id, label, choices, nested ?? (() => undefined), schema, value, change, reason);
  }
  if (kind === 'coordinate_values') {
    const values = choices?.kind === 'coordinate_values' && choices.values.kind === 'listed' ? choices.values.values : [];
    return rawField({ id, label, value, change, type: { kind: 'choices', options: options(values) } });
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
type CoordinateValues = StudioListedValues | StudioRunValues;
/** A coordinate a part may name, with its values where the part names them too. */
interface Coordinate { readonly value: JsonValue; readonly label: string; readonly values?: CoordinateValues }

const propertiesOf = (schema: Schema) => isRecord(schema.properties) ? schema.properties : {};

/** The coordinates a part offers: names alone, or names with each one's values. */
function coordinatesOf(choices: StudioDirectSettingChoices | undefined): readonly Coordinate[] {
  if (choices?.kind === 'coordinate_value') return choices.coordinates;
  return choices && 'choices' in choices ? choices.choices : [];
}

/**
 * The field of one or several values of a coordinate: its listed values offered, an integer or real known only at
 * run typed with its units, an id known only at run offered nothing.
 */
function valuesField(id: string, label: string, several: boolean, values: CoordinateValues | undefined,
  held: JsonValue | undefined, put: ((next: JsonValue) => ReturnType<RawChange>) | undefined): FieldModel {
  if (values?.kind === 'listed') {
    return rawField({ id, label, value: held, change: put, type: { kind: several ? 'choices' : 'choice', options: options(values.values) } });
  }
  const typed = values?.dtype === 'integer' ? 'integer' : values?.dtype === 'real' ? 'number' : undefined;
  if (!typed) return rawField({ id, label, value: held, type: { kind: several ? 'choices' : 'choice', options: [] } });
  const unit = values?.units ?? undefined;
  if (!several) return rawField({ id, label, value: held, unit, change: put, type: { kind: typed } });
  const field = rawField({
    id, label, value: held, unit, type: { kind: 'string' },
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
 * where its choices offer them, else from the first offered.
 */
function coordinateValueField(id: string, label: string, choices: StudioDirectSettingChoices | undefined,
  nested: (path: readonly string[]) => StudioDirectSettingChoices | undefined, schema: SettingSchema,
  value: JsonValue | undefined, change: RawChange | undefined,
  reason?: (part: readonly string[]) => string | undefined): FieldModel {
  const declared = resolve(schema.property, schema.root);
  const union = unionOf(declared, schema.root);
  const current: Held = isRecord(value) ? value : {};
  /** The coordinates of the class whose tag is `key`, or of the setting when it has no classes. */
  const offeredIn = (key: JsonValue | undefined) =>
    coordinatesOf((union?.name ? nested([String(key), 'coordinate']) : nested(['coordinate'])) ?? choices);

  const parts = (member: Schema, draft: PartDraft | undefined): FieldModel[] => {
    const coordinates = offeredIn(union?.name ? constOf(member, union.name) : undefined);
    const drafted = draft?.kind === 'member';
    const shown = drafted ? draft.coordinate : current.coordinate;
    const values = coordinates.find((choice) => choice.value === shown)?.values;
    const paired = Object.keys(propertiesOf(member)).some((key) => key === 'value' || key === 'values');
    const write = (next: Held) => { setPartDraft(id, undefined); return change!({ ...current, ...next }); };
    return Object.entries(propertiesOf(member)).flatMap(([key, nested]): FieldModel[] =>
      partFor(key, nested).map((field) => ({ ...field, reason: reason?.([key]) ?? field.reason })));
    function partFor(key: string, nested: JsonValue): FieldModel[] {
      if (union?.name === key) return [];
      if (key === 'coordinate') {
        return [rawField({
          id: `${id}.coordinate`, label: studioName('field'), value: shown,
          type: { kind: 'choice', options: options(coordinates) },
          change: change && ((next) => paired
            ? setPartDraft(id, next === current.coordinate ? undefined : { kind: 'member', coordinate: next })
            : write({ coordinate: next })),
        })];
      }
      if (key === 'value' || key === 'values') {
        const put = values && change && ((next: JsonValue) => write({ coordinate: shown ?? null, [key]: next }));
        return [valuesField(`${id}.${key}`, studioName(key === 'values' ? 'values' : 'value'), key === 'values', values, drafted ? undefined : current[key], put)];
      }
      const field = fromJsonSchema(key, nested, current[key], {
        root: schema.root, write: change && ((_, next) => write({ [key]: next })),
      });
      return [{ ...field, id: `${id}.${key}` }];
    }
  };

  if (!union?.name) {
    return { ...rawField({ id, label, value, change, type: { kind: 'group' }, parts: parts(declared, undefined) }),
      draftParts: (draft) => parts(declared, draft) };
  }
  const tag = union.name;
  const chosen = union.members.find((member) => constOf(member, tag) === current[tag]);
  /** The class `key` holding the held coordinate and values where it offers them, else the first offered. */
  const started = (key: JsonValue): JsonValue => {
    const named = propertiesOf(union.members.find((candidate) => constOf(candidate, tag) === key) ?? {});
    if (!('coordinate' in named)) return { [tag]: key };
    const paired = 'value' in named || 'values' in named;
    const coordinates = offeredIn(key);
    const listed = (choice: Coordinate | undefined) =>
      choice?.values?.kind === 'listed' && choice.values.values.length ? choice.values.values : undefined;
    const fits = (choice: Coordinate) => !paired || !!listed(choice);
    const coordinate = coordinates.find((choice) => choice.value === current.coordinate && fits(choice)) ?? coordinates.find(fits);
    if (!coordinate) return { [tag]: key };
    const first = listed(coordinate)?.[0].value ?? null;
    const held = coordinate.value === current.coordinate;
    const at = { [tag]: key, coordinate: coordinate.value };
    if ('values' in named) return { ...at, values: held && Array.isArray(current.values) ? current.values : [first] };
    if ('value' in named) return { ...at, value: held && 'value' in current ? current.value : first };
    return at;
  };
  return {
    ...rawField({
      id, label, value: chosen ? current[tag] : undefined,
      type: { kind: 'class', options: union.members.map((member) => {
        const key = constOf(member, tag);
        return { value: key, label: typeof member.title === 'string' ? member.title : String(key) };
      }) },
      parts: chosen ? parts(chosen, undefined) : [],
      change: change && ((key) => key === current[tag] ? undefined : change(started(key))),
    }),
    draftParts: (draft) => chosen ? parts(chosen, draft) : [],
  };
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
