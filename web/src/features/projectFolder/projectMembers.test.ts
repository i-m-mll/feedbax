import { describe, expect, it } from 'vitest';
import type { Refusal, StudioProjectMembers, StudioProjectSnapshot } from '@/generated/studioContracts';
import { mergeMembers } from './projectMembers';

const broken = { code: 'invalid_delta', detail: 'No such operation', at: { file: 'documents/middle.json' } } as unknown as Refusal;

const held = {
  project_id: 'chain', revision: 'a', presentation_revision: 'p', semantic_root: 'r',
  project: { documents: {}, steps: {} }, variant_names: {}, file_revisions: [], composed: {}, report_values: {},
  problems: { middle: [broken], 'wide-analysis': [broken] },
} as unknown as StudioProjectSnapshot;

const saved = (recomposed: string[], revision: string) => ({
  project_id: 'chain', revision, presentation_revision: 'p', cursor: { instance: 'backend', position: 1 },
  files: [{ kind: 'document', id: recomposed[0] }], semantic_root: 'r', documents: {}, steps: {}, sweep: null,
  file_revisions: [], declaration: { revision: 'd', authored_revision: 'd' }, settings: {}, recomposed,
  composed: {}, report_values: {}, problems: {}, variant_names: {},
}) as unknown as StudioProjectMembers;

describe('mergeMembers', () => {
  it('replaces the Problems of each recomposed document wherever they are placed', () => {
    // Caught: Problems matched by the file they are placed at, so a repaired ancestor leaves its dependents' Problems.
    const unrelated = mergeMembers(held, saved(['velocity-figure'], 'b'));
    expect(unrelated.problems).toEqual({ middle: [broken], 'wide-analysis': [broken] });
    expect(mergeMembers(unrelated, saved(['middle', 'wide-analysis'], 'c')).problems).toEqual({});
  });
});
