import { describe, expect, it } from 'vitest';
import { parseContract } from '@/generated/studioContracts';

describe('a union member sent without its tag', () => {
  it('parses as an End with its tag', () => {
    const epoch = (end: object) => parseContract('Epoch', { id: 'reach', name: 'Reach', end }).end;
    expect(epoch({ length: { value: 10 } })).toEqual({ kind: 'length', length: { kind: 'literal', value: 10 } });
    expect(epoch({})).toEqual({ kind: 'rest' });
    expect(epoch({ condition: { reference: 'arrived' }, limit: { value: 2, unit: 's' } })).toEqual({
      kind: 'until', condition: { kind: 'name', reference: 'arrived' }, limit: { value: 2, unit: 's' },
    });
  });

  it('parses as an Expression with its tag, at every depth', () => {
    const { value } = parseContract('FieldTextResult', {
      value: { function: 'max', args: [{ reference: 'speed' }, { value: 1 }] }, spans: [],
    });
    expect(value).toEqual({
      kind: 'call', function: 'max', args: [{ kind: 'name', reference: 'speed' }, { kind: 'literal', value: 1 }],
    });
  });
});
