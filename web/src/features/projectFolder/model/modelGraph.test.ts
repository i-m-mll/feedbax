import { describe, expect, it } from 'vitest';
import type { ComponentDefinition, ModelAddress } from '@/generated/studioContracts';
import { componentPorts, holds } from './modelGraph';

const address = (composites: string[], element: ModelAddress['element']): ModelAddress => ({ composites, element });
const core = address([], { kind: 'component', id: 'core' });

describe('holds', () => {
  it('counts what lies inside a composite at any depth, and the fields and ports of an element', () => {
    expect(holds(core, address(['core', 'inner'], { kind: 'component', id: 'gru' }))).toBe(true);
    expect(holds(core, address(['core'], { kind: 'graph' }))).toBe(true);
    expect(holds(core, address([], { kind: 'field', parent: { kind: 'component', id: 'core' }, path: ['size'] }))).toBe(true);
    expect(holds(core, address([], { kind: 'port', end: { owner: 'component', component: 'core', port: 'in', direction: 'input' } }))).toBe(true);
  });

  it('does not count a sibling or an element of the enclosing graph', () => {
    expect(holds(core, address([], { kind: 'component', id: 'readout' }))).toBe(false);
    expect(holds(core, address(['readout'], { kind: 'component', id: 'core' }))).toBe(false);
    expect(holds(core, address([], { kind: 'graph' }))).toBe(false);
  });
});

describe('componentPorts', () => {
  const concatenate = {
    name: 'test.Concatenate', headline: { text: 'Join' }, category: 'test', description: '',
    input_ports: ['in_0', 'in_1'], output_ports: ['output'], default_params: { n: 2 },
    port_types: { inputs: { in_0: { label: 'Part 1' }, in_1: { label: 'Part 2' } }, outputs: { output: { label: 'Joined' } } },
    dynamic_port_policy: {
      count_mode: 'integer', count_param: 'n', direction: 'input', generated_name_template: 'in_{index}',
      dynamic_port_type: { label: 'Part' },
    },
  } as unknown as ComponentDefinition;
  const registry = new Map([[concatenate.name, concatenate]]);

  it('names each port, generated ones too, by its registered label and never by its id', () => {
    const ports = componentPorts('join', { kind: 'leaf', label: 'Join', type: concatenate.name, fields: { n: 3 } }, registry);
    expect(ports.map(({ end, name }) => [end.port, name])).toEqual([
      ['in_0', 'Part 1'], ['in_1', 'Part 2'], ['in_2', 'Part 3'], ['output', 'Joined'],
    ]);
  });
});
