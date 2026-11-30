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
    return status?.kind === 'problem' && !unchanged ? undefined : status;
  };
}

/** The names of scales and panels a catalog gives that still hold: each kind's, while none of what it is named by differs. */
export function heldPartNames(values: StudioAnalyzeFigureValues, then: StoredFigureDocument, now: StoredFigureDocument) {
  const scales = (figure: StoredFigureDocument) =>
    Object.entries(figure.color_scales ?? {}).map(([key, { kind, title }]) => [key, kind, title]);
  const panels = (figure: StoredFigureDocument) =>
    Object.entries(figure.layout).map(([key, { row, col, title }]) => [key, row, col, title]);
  return {
    scales: same(scales(then), scales(now)) ? values.color_scales as PartNames : {},
    panels: same(panels(then), panels(now)) ? values.panels as PartNames : {},
  };
}
