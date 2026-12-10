// @vitest-environment jsdom

import { fireEvent, render, screen } from '@testing-library/react';
import { afterEach, expect, it } from 'vitest';
import { Button } from '@/components/ui/Button';
import { bindStudioCommand, commandInContext, keyHandled } from './studioCommands';
import { studioMenuPresentation } from './studioNativeMenu';
import { studioName } from '@/components/activity/studioVocabulary';

const seen: boolean[] = [];
const listen = (event: KeyboardEvent) => seen.push(keyHandled(event));
afterEach(() => {
  window.removeEventListener('keydown', listen);
  seen.length = 0;
});

it('leaves a window shortcut to the window when focus rests on a disabled control', () => {
  render(<>
    <Button disabled focusableWhenDisabled>Run</Button>
    <Button onKeyDown={(event) => event.preventDefault()}>Takes keys</Button>
  </>);
  window.addEventListener('keydown', listen);
  fireEvent.keyDown(screen.getByRole('button', { name: studioName('run') }), { key: 'z', metaKey: true });
  fireEvent.keyDown(screen.getByRole('button', { name: 'Takes keys' }), { key: 'z', metaKey: true });
  expect(seen).toEqual([false, true]);
});

it('draws Run Until and Resume Until in the Run menu after Run and Resume, and keeps them off the activity panel', () => {
  const commands = (['run', 'runUntil', 'resume', 'resumeUntil'] as const).map((id) =>
    bindStudioCommand(id, () => {}, { enabled: id !== 'resume' }));
  const context = { paletteOpen: false, dialog: false, editable: false, activity: false };
  const run = studioMenuPresentation(commands, context).sections.find(({ title }) => title === 'Run')!.items;
  const ids = run.map(({ id }) => id);
  expect(ids.indexOf('runUntil')).toBe(ids.indexOf('run') + 1);
  expect(ids.indexOf('resumeUntil')).toBe(ids.indexOf('resume') + 1);
  expect(Object.fromEntries(run.map(({ id, enabled }) => [id, enabled]))).toMatchObject({
    run: true, runUntil: true, resume: false, resumeUntil: true,
  });
  expect(commands.filter((command) => commandInContext(command, { ...context, activity: true }))).toEqual([]);
});

it('names Add Guard and Remove Guard by the guard they act on', () => {
  const add = bindStudioCommand('addGuard', () => {}, { instance: 'train' });
  const remove = bindStudioCommand('removeGuard', () => {}, { subject: 'train_loss < 1', instance: '["train",0]' });
  expect(add.label).not.toBe(remove.label);
  expect(remove.label).toContain('train_loss < 1');
  expect([add.selectionScoped, remove.selectionScoped]).toEqual([false, false]);
});
