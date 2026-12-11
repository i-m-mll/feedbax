import { describe, expect, it } from 'vitest';
import type { Place, StudioProjectWindowMapProblem } from '@/generated/studioContracts';
import { studioMenuPresentation } from '@/features/projectWindow/studioNativeMenu';
import { studioHelpText } from '@/help/studioHelp';
import {
  formatRefusal, refusalText, studioBytes, studioDuration, studioName, studioProblemName, type StudioNameId,
} from './studioVocabulary';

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

describe('refusal text', () => {
  const label = (place: Place) => (place.step === 'train' ? 'Reach training' : 'Elsewhere');

  it('draws a place and a run by their labels, never by their keys', () => {
    const text = formatRefusal(
      { kind: 'refused', template: '{producer} feeds {where}', slots: { producer: 'run', where: 'place' } },
      { producer: { variant: 'base', step: 'train', row: 'r0' }, where: { step: 'eval', pointer: '/inputs/model' } },
      label,
    );
    expect(text).toBe('Reach training feeds Elsewhere');
  });

  it('fills every slot of a declared code from its parameters', () => {
    const text = refusalText({ code: 'value_not_one_of', choices: ['fast', 'slow'] }, label);
    expect(text).toContain('“fast”, “slow”');
    expect(text).not.toMatch(/[{}]/);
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

// Catches: a command added to the Run menu, such as Run with Changes or a side run's Promote and Dismiss, that has a
// name but no help, so its tip and the palette say nothing about it.
it('gives every command of the Run menu a name and help', () => {
  const context = { paletteOpen: false, dialog: false, editable: false, activity: false };
  const run = studioMenuPresentation([], context).sections.find(({ title }) => title === 'Run')!.items;
  expect(run.map(({ id }) => id)).toEqual(expect.arrayContaining(['runWithChanges', 'promoteSideRun', 'dismissSideRun']));
  for (const { id, label } of run) {
    expect(label, id).toBe(studioName(id as StudioNameId));
    expect(studioHelpText(id), id).toBeTruthy();
  }
});
