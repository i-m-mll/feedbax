import { expect, it } from 'vitest';
import { inputNameLines } from './inputName';

const group = ['Hold pilot', 'Test bank'];
const output = ['Means by entry, size, level and onset', 'Cell means'];

it('sets out a shared group and output once, and each source on its own line', () => {
  const lines = inputNameLines([
    { group, name: 'Responses', output },
    { group, name: 'Responses, modulated', output },
  ]);
  expect(lines.filter((line) => line.text.includes('Test bank'))).toHaveLength(1);
  expect(lines.filter((line) => line.text.includes('Cell means'))).toHaveLength(1);
  expect(lines.filter((line) => line.context)).toHaveLength(2);
  expect(lines.filter((line) => !line.context).map((line) => line.text)).toEqual(['Responses', 'Responses, modulated']);
});

it('names each source by its own group and output where its sources differ in them', () => {
  const lines = inputNameLines([
    { group, name: 'Responses', output },
    { group: ['Hold pilot'], name: 'Nominal', output: ['Means', 'Cell means'] },
  ]);
  expect(lines.every((line) => !line.context)).toBe(true);
  expect(lines[0].text).toContain('Test bank');
  expect(lines[1].text).toContain('Means');
});
