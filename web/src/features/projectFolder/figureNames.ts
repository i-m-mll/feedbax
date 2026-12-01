import type {
  FigureElement, JsonValue, StoredFigureDocument, StudioAnalyzeFigureValues, StudioFigureBinding,
} from '@/generated/studioContracts';
import { authoredPointer } from './authoredEdits';

/** A figure and the data bound to its roles, as one revision stores them. */
export interface BoundFigure {
  readonly figure: StoredFigureDocument;
  readonly inputs: FigureElement['inputs'];
}
/**
 * What the Service says of the value stored at a path of the figure; `value` is a binding's field or a selection, as
 * stored. A group's names are all at the group's path.
 */
export type BindingStatus = (path: readonly string[], value: JsonValue) => StudioFigureBinding | undefined;
/** The names of a figure's parts, by key. */
export type PartNames = Readonly<Record<string, { readonly name: string }>>;

const same = (left: unknown, right: unknown) => JSON.stringify(left) === JSON.stringify(right);

/** The value stored at `path` in a layer: of a binding, the field it names. */
function storedAt(layer: unknown, path: readonly string[]): unknown {
  const value = path.reduce<unknown>((held, key) =>
    held !== null && typeof held === 'object' ? (held as Record<string, unknown>)[key] : undefined, layer);
  return value !== null && typeof value === 'object' && 'variable' in value ? value.variable : value;
}

/**
 * The statuses a catalog gives that still hold of `now`, where `then` is the figure the catalog is of. A name holds
 * while its value, its layer's role and that role's data are the same; a Problem, while the figure and its data are.
 * The catalog has a status of every value its figure stores: one without is the Service's fault, and raises.
 */
export function heldBindings(
  statuses: Readonly<Record<string, StudioFigureBinding>>, then: BoundFigure, now: BoundFigure,
): BindingStatus {
  const unchanged = same(then, now);
  return (path, value) => {
    const [, key, ...field] = path;
    const before = then.figure.layers[key];
    const after = now.figure.layers[key];
    if (!before || !after || before.role !== after.role || !same(then.inputs[before.role], now.inputs[after.role])) return undefined;
    const grouped = same(field, ['group']) ? (before.group ?? []).indexOf(value as string) : undefined;
    if (grouped === undefined ? !same(storedAt(before, field), value) : grouped < 0) return undefined;
    const status = statuses[authoredPointer(grouped === undefined ? path : [...path, String(grouped)])];
    if (!status && unchanged) throw new Error('The catalog has no status of a stored binding.', { cause: path });
    const refused = status?.kind === 'problem' || status?.coordinate?.kind === 'problem';
    return refused && !unchanged ? undefined : status;
  };
}

/**
 * The names a catalog gives that still hold: those of scales and of panels, while none of what they are named by
 * differs, and a layer's, which counts the layers of its mark before it, while those up to it are the same.
 */
export function heldPartNames(values: StudioAnalyzeFigureValues, then: StoredFigureDocument, now: StoredFigureDocument) {
  const scales = (figure: StoredFigureDocument) =>
    Object.entries(figure.color_scales ?? {}).map(([key, { kind, title }]) => [key, kind, title]);
  const panels = (figure: StoredFigureDocument) =>
    Object.entries(figure.layout).map(([key, { row, col, title }]) => [key, row, col, title]);
  const layers = (figure: StoredFigureDocument) => Object.entries(figure.layers).map(([key, { mark }]) => [key, mark]);
  const [before, after] = [layers(then), layers(now)];
  const moved = after.findIndex((layer, index) => !same(layer, before[index]));
  return {
    layers: Object.fromEntries(after.slice(0, moved < 0 ? undefined : moved).flatMap(([key]) =>
      values.layers[key] ? [[key, values.layers[key]]] : [])) as PartNames,
    scales: same(scales(then), scales(now)) ? values.color_scales as PartNames : {},
    panels: same(panels(then), panels(now)) ? values.panels as PartNames : {},
  };
}
