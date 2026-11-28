// @vitest-environment jsdom

import { act, fireEvent, render, screen } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import { CommandPalette } from '@window-shell/react/palette';
import { bindStudioCommand, type StudioCommand } from './studioCommands';

HTMLDialogElement.prototype.showModal = function showModal() { this.open = true; };
HTMLDialogElement.prototype.close = function close() { this.open = false; };

const Palette = ({ commands }: { commands: StudioCommand[] }) =>
  <CommandPalette commands={commands} close={() => {}} label="Command Palette" placeholder="Find a command" empty="None" />;

it('lets Return reach a filtered command once it becomes enabled', () => {
  const invoked = vi.fn();
  const commands = (enabled: boolean) => [bindStudioCommand('addComponent', invoked, { name: 'addOperation', enabled })];
  const { rerender } = render(<Palette commands={commands(false)} />);
  const input = screen.getByRole('combobox');
  fireEvent.change(input, { target: { value: 'Add Operation' } });
  rerender(<Palette commands={commands(true)} />);
  act(() => { fireEvent.keyDown(input, { key: 'Enter' }); });
  expect(invoked).toHaveBeenCalledOnce();
});
