import { describe, expect, it } from 'vitest';
import type { StudioCursor, StudioPlanStepAddress } from '@/generated/studioContracts';
import { nameId, ProjectState, runName, stepName, type Incoming, type Name, type Part, type RunValue, type StepValue } from './projectState';

/** A step's state at a position of the backend's journal: a part with its runs' tokens, or a failed check. */
type State = { readonly kind: 'part'; readonly num: number; readonly runs: ReadonlyMap<string, number> } | { readonly kind: 'failed'; readonly defect: string };
interface Op { readonly position: number; readonly part: Part; readonly step: number; readonly state: State }

const parts: readonly Part[] = ['compiled', 'checked'];
const addresses: readonly StudioPlanStepAddress[] = [0, 1, 2].map((step) => ({ variant: 'v', step_id: `s${step}` }));
const rows = ['r0', 'r1', 'r2', 'r3'];
const cursor = (position: number): StudioCursor => ({ instance: 'a', position });
const key = (step: number, row: string) => ({ variant: 'v', step: `s${step}`, row });

function random(seed: number) {
  let state = seed;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let value = Math.imul(state ^ (state >>> 15), 1 | state);
    value = (value + Math.imul(value ^ (value >>> 7), 61 | value)) ^ value;
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

/** The backend's journal: each position changes one step's part, completing the runs it held (a run kept has its token). */
function journal(next: () => number, length: number) {
  const numbers = new Map<string, number>();
  const held = new Map<string, ReadonlyMap<string, number>>();
  let token = 0;
  const ops: Op[] = [];
  for (let position = 1; position <= length; position++) {
    const part = parts[Math.floor(next() * 2)];
    const step = Math.floor(next() * addresses.length);
    const id = `${part}${step}`;
    if (part === 'checked' && next() < 0.2) {
      ops.push({ position, part, step, state: { kind: 'failed', defect: `d${position}` } });
      continue;
    }
    const before = held.get(id) ?? new Map<string, number>();
    const runs = new Map<string, number>();
    for (const row of rows) if (next() < 0.6) runs.set(row, before.has(row) && next() < 0.5 ? before.get(row)! : ++token);
    held.set(id, runs);
    numbers.set(id, (numbers.get(id) ?? 0) + 1);
    ops.push({ position, part, step, state: { kind: 'part', num: numbers.get(id)!, runs } });
  }
  return ops;
}

/** The state a step has at `position`, as a reply read there says it; a reply gives each run as a new object. */
const at = (ops: readonly Op[], part: Part, step: number, position: number) =>
  ops.filter((op) => op.part === part && op.step === step && op.position <= position).at(-1)?.state;

function incoming(step: number, state: State): Incoming {
  if (state.kind === 'failed') return { kind: 'failed', defect: state.defect };
  const items = [...state.runs].map(([row, token]) => ({ key: key(step, row), token }));
  return { kind: 'part', held: { part: state.num, rows: items, map: { requests: items.map((item) => ({ ...item })) } } };
}

/** What the entries ought to hold and how many times each was told of a change, worked out from the journal alone. */
class Model {
  steps = new Map<string, { position: number; content: string; pending: boolean; runs: Map<string, number> }>();
  runs = new Map<string, { content: number; pending: boolean }>();
  told = new Map<string, number>();

  private tell(name: Name) {
    this.told.set(nameId(name), (this.told.get(nameId(name)) ?? 0) + 1);
  }

  private settle(name: Name, held: { pending: boolean } | undefined) {
    if (held?.pending) {
      held.pending = false;
      this.tell(name);
    }
  }

  deliver(part: Part, step: number, state: State, position: number, source: 'read' | 'event') {
    const name = stepName(part, addresses[step]);
    const held = this.steps.get(nameId(name));
    const runOf = (row: string) => runName(part, key(step, row));
    if (held && (position < held.position || (position === held.position && source === 'event'))) return;
    if (held && position === held.position) {
      this.settle(name, held);
      for (const row of held.runs.keys()) this.settle(runOf(row), this.runs.get(nameId(runOf(row))));
      return;
    }
    const content = state.kind === 'part' ? `p${state.num}` : state.defect;
    if (held && held.content === content) {
      held.position = position;
      this.settle(name, held);
      for (const row of held.runs.keys()) this.settle(runOf(row), this.runs.get(nameId(runOf(row))));
      return;
    }
    const runs = held?.runs ?? new Map<string, number>();
    this.steps.set(nameId(name), { position, content, pending: false, runs: state.kind === 'part' ? new Map(state.runs) : runs });
    this.tell(name);
    if (state.kind !== 'part') return;
    for (const [row, token] of state.runs) {
      const run = this.runs.get(nameId(runOf(row)));
      if (run && run.content === token) this.settle(runOf(row), run);
      else {
        this.runs.set(nameId(runOf(row)), { content: token, pending: false });
        this.tell(runOf(row));
      }
    }
    for (const row of runs.keys()) {
      if (!state.runs.has(row)) {
        this.runs.delete(nameId(runOf(row)));
        this.tell(runOf(row));
      }
    }
  }

  readAgain() {
    const names: string[] = [];
    for (const [id, held] of [...this.steps, ...this.runs]) {
      names.push(id);
      if (!held.pending) {
        held.pending = true;
        this.told.set(id, (this.told.get(id) ?? 0) + 1);
      }
    }
    return names;
  }
}

describe('ProjectState', () => {
  it.each(Array.from({ length: 300 }, (_, seed) => seed))('holds the newest and tells once per change (seed %i)', (seed) => {
    const next = random(seed);
    const length = 24;
    const ops = journal(next, length);
    const requests: string[][] = [];
    const state = new ProjectState((names) => requests.push(names.map(nameId)));
    const model = new Model();
    const calls = new Map<string, number>();
    const everyName: Name[] = parts.flatMap((part) => addresses.flatMap((address, step) => [
      stepName(part, address), ...rows.map((row) => runName(part, key(step, row))),
    ]));
    for (const name of everyName) {
      const id = nameId(name);
      state.subscribe(name, () => calls.set(id, (calls.get(id) ?? 0) + 1));
    }

    type Delivery = { readonly op: Op } | { readonly reply: Part; readonly at: number } | { readonly again: true };
    const events: Delivery[] = ops.filter(() => next() < 0.7).map((op) => ({ op }));
    const replies: Delivery[] = Array.from({ length: Math.floor(next() * 5) }, () => (
      { reply: parts[Math.floor(next() * 2)], at: 1 + Math.floor(next() * length) }
    ));
    const agains: Delivery[] = Array.from({ length: Math.floor(next() * 3) }, () => ({ again: true }));
    const deliveries = [...events, ...replies, ...agains].map((delivery) => [next(), delivery] as const).sort(([a], [b]) => a - b);

    for (const [, delivery] of deliveries) {
      if ('op' in delivery) {
        const { part, step, state: value, position } = delivery.op;
        state.setStep(part, addresses[step], incoming(step, value), cursor(position), 'event');
        model.deliver(part, step, value, position, 'event');
      } else if ('reply' in delivery) {
        const steps = addresses.flatMap((address, step) => {
          const value = at(ops, delivery.reply, step, delivery.at);
          return value ? [{ address, incoming: incoming(step, value) }] : [];
        });
        state.read(delivery.reply, steps, addresses, cursor(delivery.at));
        addresses.forEach((_, step) => {
          const value = at(ops, delivery.reply, step, delivery.at);
          if (value) model.deliver(delivery.reply, step, value, delivery.at, 'read');
        });
      } else {
        const before = requests.length;
        state.readAgain();
        const names = model.readAgain();
        expect(requests.length - before).toBe(names.length ? 1 : 0);
        if (names.length) expect([...requests.at(-1)!].sort()).toEqual([...names].sort());
      }
      expect(Object.fromEntries(calls)).toEqual(Object.fromEntries(model.told));
    }

    for (const name of everyName) {
      const entry = state.get<StepValue & RunValue>(name);
      const id = nameId(name);
      if (name.of === 'step') {
        const held = model.steps.get(id);
        expect(entry.pending, id).toBe(held?.pending ?? false);
        const value = entry.value as StepValue | undefined;
        expect(value && (value.kind === 'part' ? `p${value.part}` : String((value as { defect: unknown }).defect)), id).toBe(held?.content);
      } else {
        const held = model.runs.get(id);
        expect(entry.pending, id).toBe(held?.pending ?? false);
        const rowItem = (entry.value as RunValue | undefined)?.['']?.[0] as { token: number } | undefined;
        expect(rowItem?.token, id).toBe(held?.content);
      }
    }
  });
});
