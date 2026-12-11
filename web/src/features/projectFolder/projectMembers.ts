import type { StudioAuthoredFileRevision, StudioProjectMembers, StudioProjectSnapshot } from '@/generated/studioContracts';
import { addressKey } from './authoredEdits';

const without = <T>(record: Record<string, T> | undefined, names: Iterable<string>) => {
  const kept = { ...record };
  for (const name of names) delete kept[name];
  return kept;
};

const byCodePoints = (a: string, b: string) => a < b ? -1 : a > b ? 1 : 0;

/** The order the Service lists a family's members in: by file name, `name.json`. */
const byFileName = (left: string, right: string) => byCodePoints(`${left}.json`, `${right}.json`);

/**
 * `record` with `values` set and the names given null removed, in the Service's order; absent when it was and nothing
 * is named.
 */
const presentInto = <T>(record: Record<string, T> | undefined, values: Record<string, T | null>) => {
  if (record === undefined && !Object.keys(values).length) return undefined;
  const merged = { ...record };
  for (const [name, value] of Object.entries(values)) {
    if (value === null) delete merged[name];
    else merged[name] = value;
  }
  return Object.fromEntries(Object.keys(merged).sort(byFileName).map((name) => [name, merged[name]]));
};

const families: Record<string, string> = { document: 'documents', step: 'steps', variant: 'variants' };

/** The order the Service lists file revisions in: by the file's path in the folder. */
const byPath = ({ address: a }: StudioAuthoredFileRevision, { address: b }: StudioAuthoredFileRevision) =>
  byCodePoints(`${families[a.kind]}/${a.id}.json`, `${families[b.kind]}/${b.id}.json`);

/**
 * The snapshot `held` with the members of a later revision merged in: the named files' members and revisions, and
 * the composed values, report values and Problems of the documents recomposed. `held` must be the revision the
 * members follow, so that every file they do not name is unchanged.
 */
export function mergeMembers(held: StudioProjectSnapshot, members: StudioProjectMembers): StudioProjectSnapshot {
  const named = new Set(members.files.map(addressKey));
  const sweepNamed = members.files.some(({ kind }) => kind === 'declaration' || kind === 'variant');
  const recomposed = new Set(members.recomposed);
  const { sweep: _sweep, documents: _documents, steps: _steps, ...rest } = held.project;
  const documents = presentInto(held.project.documents, members.documents);
  const steps = presentInto(held.project.steps, members.steps);
  const project = {
    ...rest,
    ...(documents ? { documents } : {}),
    ...(steps ? { steps } : {}),
    sweep: members.sweep,
  };
  const variantNames = sweepNamed ? members.variant_names : Object.fromEntries(
    Object.entries(members.variant_names).map(([variant, names]) => {
      const before = held.variant_names[variant];
      return [variant, {
        documents: { ...without(before?.documents, Object.keys(members.documents)), ...names.documents },
        steps: { ...without(before?.steps, Object.keys(members.steps)), ...names.steps },
      }];
    }),
  );
  const presentationNamed = members.files.some(({ kind }) => kind === 'presentation');
  return {
    ...held,
    revision: members.revision,
    presentation_revision: members.presentation_revision,
    project,
    variant_names: variantNames,
    file_revisions: [
      ...held.file_revisions.filter(({ address }) => !named.has(addressKey(address))),
      ...members.file_revisions,
    ].sort(byPath),
    declaration: members.declaration,
    settings: members.settings,
    composed: { ...without(held.composed, recomposed), ...members.composed },
    report_values: { ...without(held.report_values, recomposed), ...members.report_values },
    problems: { ...without(held.problems, recomposed), ...members.problems },
    ...(presentationNamed ? {
      presentation: members.presentation ?? null, presentation_error: members.presentation_error ?? null,
    } : {}),
  };
}
