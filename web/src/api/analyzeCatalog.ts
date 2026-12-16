import type {
  StudioAnalyzeAuthoring, StudioChoice, StudioCoordinateChoice, StudioDependentChoices, StudioFigurePort, StudioListedValues,
  StudioMemberChoices, StudioNameChoices, StudioRunValues, StudioValueChoices,
} from '@/generated/studioContracts';

/** Values the plan knows, as choices. Every member of a catalog that names one list holds the same array. */
export type ListedValues = Omit<StudioListedValues, 'values'> & { readonly values: readonly StudioChoice[] };
export type CoordinateValues = ListedValues | StudioRunValues;
export type CoordinateChoice = Omit<StudioCoordinateChoice, 'values'> & { readonly values: CoordinateValues };
export type FigurePort = Omit<StudioFigurePort, 'selection'> & { readonly selection: readonly CoordinateChoice[] };
export type ValueChoices = Omit<StudioValueChoices, 'coordinates'> & { readonly coordinates: readonly CoordinateChoice[] };
type MemberChoices = Omit<StudioMemberChoices, 'values'> & { readonly values: CoordinateValues };
export type DirectSettingChoices = StudioNameChoices | ValueChoices | MemberChoices;
type DependentChoices = Omit<StudioDependentChoices, 'by_value'> & { readonly by_value: Readonly<Record<string, DirectSettingChoices>> };
export type SettingChoices = DirectSettingChoices | DependentChoices;

type Resolved = 'value_lists' | 'choices' | 'figure_inputs' | 'figure_outputs';
/** A step's authoring catalog, with each list of choices in the place of its index. */
export type AnalyzeCatalog = Omit<StudioAnalyzeAuthoring, Resolved> & {
  readonly choices: Readonly<Record<string, Readonly<Record<string, SettingChoices>>>>;
  readonly figure_inputs: Readonly<Record<string, FigurePort>>;
  readonly figure_outputs: Readonly<Record<string, Readonly<Record<string, FigurePort>>>>;
};

const mapped = <T, R>(members: Readonly<Record<string, T>> | undefined, read: (member: T) => R): Record<string, R> =>
  Object.fromEntries(Object.entries(members ?? {}).map(([key, member]) => [key, read(member)]));

export function analyzeCatalog({ value_lists, choices, figure_inputs, figure_outputs, ...reply }: StudioAnalyzeAuthoring): AnalyzeCatalog {
  const made = new Map<number, readonly StudioChoice[]>();
  /** The choices of the list at `index`, made when it is first named. */
  function listed(index: number) {
    const held = made.get(index);
    if (held) return held;
    const { values, labels } = value_lists[index] ?? {};
    if (!values || labels?.length !== values.length) throw new Error(`The Analyze reply has no choices at ${index}`);
    const list = values.map((value, at) => ({ value, label: labels[at] }));
    made.set(index, list);
    return list;
  }
  const valuesOf = (values: StudioListedValues | StudioRunValues): CoordinateValues =>
    values.kind === 'listed' ? { ...values, values: listed(values.values) } : values;
  const coordinate = (choice: StudioCoordinateChoice): CoordinateChoice => ({ ...choice, values: valuesOf(choice.values) });
  const port = (offered: StudioFigurePort): FigurePort => ({ ...offered, selection: offered.selection.map(coordinate) });
  function direct(setting: StudioNameChoices | StudioValueChoices | StudioMemberChoices): DirectSettingChoices {
    if (setting.kind === 'coordinate_value') return { ...setting, coordinates: setting.coordinates.map(coordinate) };
    return setting.kind === 'coordinate_values' ? { ...setting, values: valuesOf(setting.values) } : setting;
  }
  return {
    ...reply,
    choices: mapped(choices, (settings) => mapped(settings, (setting) =>
      setting.kind === 'by_setting' ? { ...setting, by_value: mapped(setting.by_value, direct) } : direct(setting))),
    figure_inputs: mapped(figure_inputs, port),
    figure_outputs: mapped(figure_outputs, (products) => mapped(products, port)),
  };
}
