import { expect, it } from 'vitest';
import type { StudioFieldFunction } from '@/generated/studioContracts';
import { completions, nameText, parameterLabel, valueKind, type FieldModel } from './fieldModel';

const model = {
  names: [{ id: 'speed', name: 'speed', type: { base: 'real', dimensions: {} } }],
  functions: [{ id: 'sigmoid', signature: 'sigmoid(x)' }, { id: 'sqrt', signature: 'sqrt(x)' }],
} as unknown as FieldModel;
const offered = (before: string) => completions(model, before).items.map(({ label }) => label);

it('offers nothing for the unit after a number', () => {
  expect(offered('0.02 s')).toEqual([]);
  expect(offered('5ms')).toEqual([]);
  expect(offered('.5 s')).toEqual([]);
});

it('offers names and functions where an identifier can stand', () => {
  expect(offered('s')).toEqual(['speed', 'sigmoid', 'sqrt']);
  expect(offered('2 * s')).toEqual(['speed', 'sigmoid', 'sqrt']);
  expect(offered('x2 + sq')).toEqual(['sqrt']);
});

// Catches a constant completed as a call, whose text the user would have to repair.
it('completes a function of no argument as its name', () => {
  const constant = { names: [], functions: [{ id: 'pi', signature: 'pi', max_args: 0 }] } as unknown as FieldModel;
  expect(completions(constant, '2 * p').items.map(({ insert }) => insert)).toEqual(['pi']);
});

it('reads a sequence rule at the field root as a Sweep and a choice over one as a Draw', () => {
  const rule = { kind: 'sequence', rule: 'linspace', first: { kind: 'literal', value: 0 }, last: { kind: 'literal', value: 1 },
    count: { kind: 'literal', value: 5 } } as const;
  expect(valueKind(rule, [])).toBe('sweep');
  expect(valueKind({ kind: 'draw', family: 'choice', args: [rule] }, [])).toBe('draw');
});

// Catches a repeated argument labelled from the start of the call rather than past its fixed parameters, or left unlabelled.
it('labels a variadic call\'s fixed arguments by their parameters and the rest by its repeated parameter', () => {
  const choice = {
    id: 'choice', label: 'Random choice', signature: 'choice(p, *options)', display_class: 'draw', min_args: 2, max_args: null,
    parameters: [{ name: 'p', label: 'Probabilities' }], variadic_parameter: { name: 'options', label: 'Option' },
  } satisfies StudioFieldFunction;
  expect([0, 1, 2].map((index) => parameterLabel(choice, index))).toEqual(['Probabilities', 'Option', 'Option']);
  expect(() => parameterLabel({ ...choice, variadic_parameter: null }, 1)).toThrow();
});

it('writes a name that is not an identifier in single quotes, since double quotes write text', () => {
  expect(nameText('speed')).toBe('speed');
  expect(nameText('cell:unit')).toBe("'cell:unit'");
  expect(nameText('nan')).toBe("'nan'");
  expect(nameText("it's a\\b")).toBe("'it\\'s a\\\\b'");
});
