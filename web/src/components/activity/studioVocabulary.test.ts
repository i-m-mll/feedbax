import { describe, expect, it } from 'vitest';
import type { StudioProjectWindowMapProblem } from '@/generated/studioContracts';
import { studioBytes, studioDuration, studioProblemName } from './studioVocabulary';

const problem = (document_path: string | null): StudioProjectWindowMapProblem => ({
  code: 'invalid_payload', path: 'payload.trial_documents.model', detail: 'Invalid.', variant: null, step: 'train', row: null,
  place: { part: 'model', document: 'model' }, document_path,
});

describe('studioProblemName', () => {
  it('names a problem by the field it points into, never by a pointer or an index', () => {
    expect(studioProblemName(problem('/interior/components'))).toBe('Components');
    expect(studioProblemName(problem('/terms/0'))).toBe('Terms');
    expect(studioProblemName(problem('/links/{"element":{"kind":"field","path":["reset"]}}'))).toBe('Links');
  });

  it('names a problem about a whole document by its place', () => {
    expect(studioProblemName(problem(null))).toBe('Model');
    expect(studioProblemName(problem(''))).toBe('Model');
  });
});

describe('studioBytes', () => {
  it('reads a size as a short number and a spaced unit, carrying to the next unit on rounding', () => {
    expect(studioBytes(470_996).replace(/\s/g, ' ')).toBe('471 kB');
    expect(studioBytes(999_999).replace(/\s/g, ' ')).toBe('1 MB');
    expect(studioBytes(812).replace(/\s/g, ' ')).toBe('812 B');
  });
});

// Catches: a length just under a unit's boundary drawn as "59 min 60 s" or "1 h 60 min" rather than the next unit.
it('rounds a duration across a unit boundary into the larger unit', () => {
  expect(studioDuration(59.6)).toBe(studioDuration(60));
  expect(studioDuration(3599.6)).toBe(studioDuration(3600));
  expect(studioDuration(7199.9)).toBe(studioDuration(7200));
  expect(studioDuration(7140)).not.toBe(studioDuration(7200));
});
