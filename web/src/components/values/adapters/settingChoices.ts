import type { JsonValue, OperationDefinition, StudioSettingChoices } from '@/generated/studioContracts';
import { studioName } from '@/components/activity/studioVocabulary';
import type { FieldModel, FieldOption } from '../fieldModel';
import { isRecord, rawField, type RawChange } from './raw';

/** How a setting names what its bound dataset or Model offers: the kind the operation declares for it. */
export type SettingChoiceKind = StudioSettingChoices['kind'];

const several: ReadonlySet<SettingChoiceKind> = new Set(['dimensions', 'coordinates', 'model_states']);

const options = (choices: readonly { value: JsonValue; label: string }[]): FieldOption[] =>
  choices.map(({ value, label }) => ({ value, label }));

/**
 * A setting that names a variable, dimensions, coordinates or coordinate values of the dataset its operation reads, or
 * states of its Model, offered only the Service's choices under their labels. A setting whose input is not bound or
 * planned offers none.
 */
export function settingChoiceField({ id, label, kind, choices, value, change }: {
  id: string; label: string; kind: SettingChoiceKind; choices: StudioSettingChoices | undefined;
  value: JsonValue | undefined; change?: RawChange;
}): FieldModel {
  if (kind === 'coordinate_value') {
    return coordinateValueField(id, label, choices?.kind === 'coordinate_value' ? choices : undefined, value, change);
  }
  if (kind === 'coordinate_values') {
    const values = choices?.kind === 'coordinate_values' && choices.values.kind === 'listed' ? choices.values.values : [];
    return rawField({ id, label, value, change, type: { kind: 'choices', options: options(values) } });
  }
  const offered = choices && 'choices' in choices ? options(choices.choices) : [];
  return rawField({ id, label, value, change, type: { kind: several.has(kind) ? 'choices' : 'choice', options: offered } });
}

function coordinateValueField(id: string, label: string, choices: Extract<StudioSettingChoices, { kind: 'coordinate_value' }> | undefined,
  value: JsonValue | undefined, change: RawChange | undefined): FieldModel {
  const current = isRecord(value) ? value : {};
  const chosen = choices?.coordinates.find((coordinate) => coordinate.value === current.coordinate);
  const coordinate = rawField({
    id: `${id}.coordinate`, label: studioName('field'), value: current.coordinate,
    type: { kind: 'choice', options: options(choices?.coordinates ?? []) },
    change: change && ((next) => change({ coordinate: next })),
  });
  const writeValue: RawChange | undefined = change && ((next) => change({ ...current, value: next }));
  const values = chosen?.values;
  const member = rawField({
    id: `${id}.value`, label: studioName('value'), value: current.value, change: values && writeValue,
    type: values?.kind === 'listed' ? { kind: 'choice', options: options(values.values) }
      : values?.numeric ? { kind: 'number' } : { kind: 'choice', options: [] },
  });
  return rawField({ id, label, value, change, type: { kind: 'group' }, parts: [coordinate, member] });
}

/** The kind of each setting an operation's inputs declare as naming what the bound dataset or Model offers. */
export function declaredSettingKinds(inputs: OperationDefinition['inputs']): Record<string, SettingChoiceKind> {
  const kinds: Record<string, SettingChoiceKind> = {};
  for (const port of Object.values(inputs)) {
    if (!('schema_ids' in port)) {
      const model = 'selectors' in port ? port.selectors ?? {} : {};
      for (const [setting, kind] of Object.entries(model)) if (kind === 'model_states') kinds[setting] = kind;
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
