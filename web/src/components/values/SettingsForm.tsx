import type { JsonValue } from '@/generated/studioContracts';
import { fromJsonSchema, type SchemaContext } from './adapters/jsonSchema';
import { declarationHelpId } from '@/help/studioHelp';
import type { FieldModel } from './fieldModel';
import { ValueField } from './ValueField';

export interface SettingsFormProps extends Omit<SchemaContext, 'root'> {
  /** A JSON schema of an object: a method's `settings_schema`, a figure template's, a task's `parameter_schema`. */
  readonly schema: JsonValue;
  readonly value: JsonValue | undefined;
  /** The key of the declaration whose settings these are, whose parameters' help the fields show. */
  readonly declaration?: string;
}

function withHelp(model: FieldModel, declaration: string): FieldModel {
  const help = model.path?.length ? declarationHelpId(declaration, { section: 'params', name: model.path.join('.') }) : model.help;
  const parts = model.type.kind === 'group' ? model.parts?.map((part) => withHelp(part, declaration)) : model.parts;
  return { ...model, help, parts };
}

/** The fields of a settings form: one per declared value, a nested object as a group whose parts are its values. */
export function settingsFields({ schema, value, declaration, ...context }: SettingsFormProps): readonly FieldModel[] {
  const root = fromJsonSchema('', schema, value ?? {}, { root: schema, ...context }, []);
  const fields = root.type.kind === 'group' ? root.parts ?? [] : [root];
  return declaration ? fields.map((field) => withHelp(field, declaration)) : fields;
}

/** One `ValueField` row per declared value, a nested object as a group of indented rows. */
export function SettingsForm(props: SettingsFormProps) {
  return <>{settingsFields(props).map((model) => <ValueField key={model.id} model={model} />)}</>;
}
