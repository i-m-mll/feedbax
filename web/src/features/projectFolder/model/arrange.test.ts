import { describe, expect, it } from 'vitest';
import { arrange, type ArrangeWire } from './arrange';

/** A graph from `wires` written `source>target`, with `~` for a wire that carries a Delay; every card 180 by 60. */
function graph(lines: string[]) {
  const wires: ArrangeWire[] = lines.map((line) => {
    const delayed = line.includes('~');
    const [source, target] = line.split(/[>~]/);
    return { source, target, physical: false, delayed };
  });
  const ids = [...new Set(wires.flatMap(({ source, target }) => [source, target]))];
  const placed = arrange(ids.map((id) => ({ id, width: 180, height: 60 })), wires, 'in', 'out');
  const flipped = [...placed].filter(([, at]) => at.flipped).map(([id]) => id).sort();
  const leftToRight = (...names: string[]) => names.map((name) => placed.get(name)!.x)
    .every((x, index, all) => index === 0 || all[index - 1] + 90 <= x);
  return { placed, flipped, leftToRight };
}

describe('arrange', () => {
  it('flips the sensors of nested loops beneath a forward chain, the inner loop above the outer', () => {
    const { placed, flipped, leftToRight } = graph([
      'in>outerError', 'outerError>outerGain', 'outerGain>innerError', 'innerError>innerGain', 'innerGain>plant', 'plant>out',
      'plant~positionSensor', 'positionSensor>outerError', 'plant~velocitySensor', 'velocitySensor>velocityFilter', 'velocityFilter>innerError',
    ]);
    expect(flipped).toEqual(['positionSensor', 'velocityFilter', 'velocitySensor']);
    expect(leftToRight('in', 'outerError', 'outerGain', 'innerError', 'innerGain', 'plant', 'out')).toBe(true);
    expect(leftToRight('velocityFilter', 'velocitySensor')).toBe(true);
    expect(placed.get('positionSensor')!.y).toBeGreaterThan(placed.get('velocitySensor')!.y);
    expect(placed.get('velocitySensor')!.y).toBeGreaterThan(placed.get('plant')!.y);
  });

  it('draws a loop inside a return chain unflipped beneath the chain', () => {
    const { placed, flipped, leftToRight } = graph([
      'in>error', 'error>controller', 'controller>force', 'force>plant', 'plant>out', 'plant~damping', 'damping>force',
      'plant~sensor', 'sensor>innovation', 'innovation>estimate', 'estimate>error', 'estimate~predictor', 'predictor>innovation',
    ]);
    expect(flipped).toEqual(['damping', 'estimate', 'innovation', 'sensor']);
    expect(leftToRight('error', 'controller', 'force', 'plant')).toBe(true);
    expect(leftToRight('estimate', 'innovation', 'sensor')).toBe(true);
    expect(placed.get('predictor')!.y).toBeGreaterThan(placed.get('innovation')!.y);
  });

  it('opens a loop of forward cards at its delayed wire, so the chain reads in the order a step computes it', () => {
    // rlrmp3's delayed point mass: the sensing chain also feeds outputs, so every card is forward.
    const { flipped, leftToRight } = graph([
      'in>goal', 'goal>error', 'goal>out', 'plant~split', 'split>error', 'split>negate', 'split>feedback', 'error>feedback',
      'negate>feedback', 'feedback>sensed', 'noise>sensed', 'sensed>controllerInput', 'sensed>out', 'in>controllerInput',
      'controllerInput>cell', 'cell>readout', 'readout>drive', 'readout>out', 'drive>plant', 'in>plant', 'plant>out',
    ]);
    expect(flipped).toEqual([]);
    expect(leftToRight('split', 'feedback', 'sensed', 'controllerInput', 'cell', 'readout', 'drive', 'plant')).toBe(true);
  });

  it('keeps a delayed wire that closes no loop running forward', () => {
    const { flipped, leftToRight } = graph(['in>a', 'a~b', 'b>out']);
    expect(flipped).toEqual([]);
    expect(leftToRight('in', 'a', 'b', 'out')).toBe(true);
  });

  it('chooses the forward cards of a 40-card loop with many paths through it at once', () => {
    // A path walk is exponential here: each card feeds the next two, and the last feeds every fourth back through a Delay.
    const cards = Array.from({ length: 40 }, (_, index) => `c${index}`);
    const { flipped, leftToRight } = graph([
      'in>c0', 'c39>out', ...cards.flatMap((card, index) => cards.slice(index + 1, index + 3).map((next) => `${card}>${next}`)),
      ...cards.filter((_, index) => index % 4 === 0).map((card) => `c39~${card}`),
    ]);
    expect(flipped).toEqual([]);
    expect(leftToRight('c0', 'c13', 'c26', 'c39')).toBe(true);
  });
});
