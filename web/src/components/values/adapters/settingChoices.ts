import type { JsonValue, OperationDefinition, StudioSettingChoices } from '@/generated/studioContracts';
import { studioName, studioReason } from '@/components/activity/studioVocabulary';
import type { FieldModel, FieldOption } from '../fieldModel';
import { setPartDraft, type PartDraft } from '../partDrafts';
import { constOf, fromJsonSchema, resolve, unionOf, type Schema } from './jsonSchema';
import { isRecord, rawField, type RawChange } from './raw';

/** How a setting names what its bound dataset or Model offers: the kind the operation declares for it. */
export type SettingChoiceKind = StudioSettingChoices['kind'];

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
 * holds a list of them. A setting whose input is not bound or planned offers none.
 */
export function settingChoiceField({ id, label, kind, several, choices, schema, value, change, reason }: {
  id: string; label: string; kind: SettingChoiceKind; several: boolean; choices: StudioSettingChoices | undefined;
  schema: SettingSchema; value: JsonValue | undefined; change?: RawChange;
  /** The Problem of a part of the setting's value, at its path within the value. */
  reason?: (part: readonly string[]) => string | undefined;
}): FieldModel {
  if (kind === 'coordinate_value') {
    return coordinateValueField(id, label, choices?.kind === 'coordinate_value' ? choices : undefined, schema, value, change, reason);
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

type ValueChoices = Extract<StudioSettingChoices, { kind: 'coordinate_value' }>;
type Held = Readonly<Record<string, JsonValue>>;

const propertiesOf = (schema: Schema) => isRecord(schema.properties) ? schema.properties : {};

/**
 * A coordinate and one of its values (`value`) or several (`values`), beside any plain values the setting also holds;
 * or, for a setting that is one of several tagged classes, a choice of class whose parts are the chosen class's. A
 * newly chosen coordinate is held as a draft until its values are chosen, since the setting holds both or neither.
 * A newly chosen class starts from the held coordinate and values where it has them, else from the first offered.
 */
function coordinateValueField(id: string, label: string, choices: ValueChoices | undefined, schema: SettingSchema,
  value: JsonValue | undefined, change: RawChange | undefined,
  reason?: (part: readonly string[]) => string | undefined): FieldModel {
  const declared = resolve(schema.property, schema.root);
  const union = unionOf(declared, schema.root);
  const current: Held = isRecord(value) ? value : {};
  const coordinates = choices?.coordinates ?? [];
  const valuesOf = (coordinate: JsonValue | undefined) => coordinates.find((choice) => choice.value === coordinate)?.values;

  const parts = (member: Schema, draft: PartDraft | undefined): FieldModel[] => {
    const drafted = draft?.kind === 'member';
    const shown = drafted ? draft.coordinate : current.coordinate;
    const values = valuesOf(shown);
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
        const several = key === 'values';
        const held = drafted ? undefined : current[key];
        const label = studioName(several ? 'values' : 'value');
        const put = (next: JsonValue) => write({ coordinate: shown ?? null, [key]: next });
        if (several && values?.kind === 'at_run' && values.numeric) {
          const field = rawField({
            id: `${id}.${key}`, label, value: held, type: { kind: 'string' },
            change: change && ((text) => {
              const numbers = typedNumbers(String(text));
              return numbers ? put(numbers) : studioReason('takesNumber', label);
            }),
          });
          return [{ ...field, text: Array.isArray(held) ? held.join(', ') : '' }];
        }
        return [rawField({
          id: `${id}.${key}`, label, value: held, change: values && change && put,
          type: values?.kind === 'listed' ? { kind: several ? 'choices' : 'choice', options: options(values.values) }
            : values?.numeric && !several ? { kind: 'number' } : { kind: 'choice', options: [] },
        })];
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
  /** The class `key` holding the held coordinate and values where it names them, else the first offered. */
  const started = (key: JsonValue): JsonValue => {
    const member = union.members.find((candidate) => constOf(candidate, tag) === key);
    const named = propertiesOf(member ?? {});
    if (!('coordinate' in named)) return { [tag]: key };
    const paired = 'value' in named || 'values' in named;
    const listed = (coordinate: JsonValue | undefined) => {
      const values = valuesOf(coordinate);
      return values?.kind === 'listed' && values.values.length ? values.values : undefined;
    };
    const coordinate = current.coordinate !== undefined && (!paired || listed(current.coordinate)) ? current.coordinate
      : coordinates.find((choice) => !paired || listed(choice.value))?.value;
    if (coordinate === undefined) return { [tag]: key };
    const first = listed(coordinate)?.[0].value ?? null;
    const held = coordinate === current.coordinate;
    if ('values' in named) return { [tag]: key, coordinate, values: held && Array.isArray(current.values) ? current.values : [first] };
    if ('value' in named) return { [tag]: key, coordinate, value: held && 'value' in current ? current.value : first };
    return { [tag]: key, coordinate };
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
      kinds[setting] = typeof selector === 'string' ? selector : 'coordinate_values';
    }
  }
  return kinds;
}
