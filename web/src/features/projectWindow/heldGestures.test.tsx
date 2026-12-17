// @vitest-environment jsdom

import { act, render } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { useState } from 'react';
import {
  editedRun, heldRunOf, holdEdit, holdSelection, holdWhile, namedRunOf, pendingRun, useCommandSource, useHeldGestures,
  useWindowCommands, type ReadState,
} from './heldGestures';
import { bindStudioCommand, type StudioCommand } from './studioCommands';

interface State {
  readonly settled: boolean;
  readonly failed?: boolean;
  /** The commands that apply now. */
  readonly applying: readonly ('undo' | 'redo' | 'run')[];
}

function workspace(log: string[]) {
  let commands: Record<string, StudioCommand> = {};
  function Workspace({ settled, failed = false, applying }: State) {
    useHeldGestures(settled, failed);
    commands = Object.fromEntries((['undo', 'redo', 'run'] as const).map((id) =>
      [id, bindStudioCommand(id, () => log.push(id), { enabled: applying.includes(id) })]));
    return null;
  }
  const view = render(<Workspace settled applying={['undo', 'redo', 'run']} />);
  return {
    update: (state: State) => act(() => view.rerender(<Workspace {...state} />)),
    invoke: (id: string) => act(() => commands[id].run()),
  };
}

it('runs the gestures held while unsettled in the order made, each as it applies once settled', () => {
  const log: string[] = [];
  const { update, invoke } = workspace(log);
  update({ settled: false, applying: ['undo'] });
  invoke('undo');
  invoke('redo');
  invoke('run');
  expect(log).toEqual([]);
  update({ settled: true, applying: ['undo', 'redo', 'run'] });
  expect(log).toEqual(['undo', 'redo', 'run']);
});

it('skips a held gesture that no longer applies and still runs the next', () => {
  const log: string[] = [];
  const { update, invoke } = workspace(log);
  update({ settled: false, applying: ['undo', 'redo', 'run'] });
  invoke('undo');
  invoke('redo');
  invoke('run');
  update({ settled: true, applying: ['undo', 'run'] });
  expect(log).toEqual(['undo', 'run']);
});

// Catches: a Run made before the statuses it reads are checked that is dropped, run twice, or passed by a later gesture,
// and a Run kept although the check it waits for failed.
it('keeps a gesture whose reads are pending, and those after it, once settled, and drops one whose read failed', () => {
  const log: string[] = [];
  let commands: Record<string, StudioCommand> = {};
  function Workspace({ settled, check }: { settled: boolean; check: ReadState }) {
    useHeldGestures(settled, false, () => check);
    commands = {
      run: bindStudioCommand('run', () => log.push('run'), { enabled: check !== 'failed', reads: { checked: ['train'] } }),
      undo: bindStudioCommand('undo', () => log.push('undo')),
    };
    return null;
  }
  const view = render(<Workspace settled={false} check="pending" />);
  const update = (settled: boolean, check: ReadState) => act(() => view.rerender(<Workspace settled={settled} check={check} />));
  const invoke = (id: string) => act(() => commands[id].run());
  invoke('run');
  update(true, 'pending');
  expect(log).toEqual([]);
  update(true, 'known');
  update(true, 'known');
  expect(log).toEqual(['run']);
  log.length = 0;

  update(false, 'pending');
  invoke('run');
  invoke('undo');
  update(true, 'pending');
  expect(log).toEqual([]);
  update(true, 'known');
  expect(log).toEqual(['run', 'undo']);

  update(true, 'pending');
  invoke('run');
  update(true, 'failed');
  update(true, 'known');
  expect(log).toEqual(['run', 'undo']);
});

/** A workspace whose steps are compiled or pending as `pending` says, with an edit and a selection change to make. */
function stepsWorkspace(log: string[]) {
  function Workspace({ pending }: { pending: readonly string[] }) {
    useHeldGestures(true, false, (part, step) => part === 'compiled' && pending.includes(step) ? 'pending' : 'known');
    return null;
  }
  const view = render(<Workspace pending={[]} />);
  return {
    pending: (steps: readonly string[]) => act(() => view.rerender(<Workspace pending={steps} />)),
    edit: (step: string) => act(() => holdEdit(() => log.push(`edit ${step}`), { compiled: [step] })),
    select: (step: string) => act(() => holdSelection(() => log.push(`select ${step}`))),
  };
}

// Catches: an edit on a compiled step held for the compile of another, and one on a pending step made before it has runs.
it('makes an edit on a compiled step at once while another step is pending, and one on the pending step once it compiles', () => {
  const log: string[] = [];
  const { pending, edit } = stepsWorkspace(log);
  pending(['evaluate']);
  edit('train');
  expect(log).toEqual(['edit train']);
  edit('evaluate');
  expect(log).toEqual(['edit train']);
  pending([]);
  expect(log).toEqual(['edit train', 'edit evaluate']);
});

// Catches: a selection change that passes a held edit, which then acts on the other selection, and one that waits for a
// window command, which acts on the selection it finds.
it('holds a selection change behind a held edit, and not behind a held window command', () => {
  const log: string[] = [];
  const { pending, edit, select } = stepsWorkspace(log);
  pending(['evaluate']);
  edit('evaluate');
  select('train');
  expect(log).toEqual([]);
  pending([]);
  expect(log).toEqual(['edit evaluate', 'select train']);

  log.length = 0;
  let run: StudioCommand | undefined;
  function Window({ check }: { check: ReadState }) {
    useHeldGestures(true, false, () => check);
    run = bindStudioCommand('run', () => log.push('run'), { reads: { checked: ['train'] } });
    useWindowCommands([run]);
    return null;
  }
  const view = render(<Window check="pending" />);
  act(() => run!.run());
  act(() => holdSelection(() => log.push('select evaluate')));
  expect(log).toEqual(['select evaluate']);
  act(() => view.rerender(<Window check="known" />));
  expect(log).toEqual(['select evaluate', 'run']);
});

it('discards what is held when a save fails', () => {
  const log: string[] = [];
  const { update, invoke } = workspace(log);
  update({ settled: false, applying: ['undo', 'redo', 'run'] });
  invoke('undo');
  invoke('run');
  update({ settled: false, failed: true, applying: ['undo', 'redo', 'run'] });
  update({ settled: true, failed: true, applying: ['undo', 'redo', 'run'] });
  expect(log).toEqual([]);
  invoke('run');
  expect(log).toEqual(['run']);
});

it('resolves a held window command to the window\'s command of the state it finds', () => {
  const log: string[] = [];
  let run: StudioCommand | undefined;
  function Workspace({ settled, selected }: { settled: boolean; selected: string }) {
    useHeldGestures(settled, false);
    run = bindStudioCommand('duplicateStep', () => log.push(selected), { subject: selected });
    useWindowCommands([run]);
    return null;
  }
  const view = render(<Workspace settled selected="train" />);
  act(() => view.rerender(<Workspace settled={false} selected="train" />));
  act(() => run!.run());
  act(() => view.rerender(<Workspace settled selected="train-2" />));
  expect(log).toEqual(['train-2']);
});

it('runs a view command at once while unsettled, unless a gesture made before it is held', () => {
  const log: string[] = [];
  let commands: StudioCommand[] = [];
  function Workspace({ settled }: { settled: boolean }) {
    useHeldGestures(settled, false);
    commands = [
      bindStudioCommand('undo', () => log.push('undo')),
      bindStudioCommand('model', () => log.push('model')),
    ];
    return null;
  }
  const view = render(<Workspace settled={false} />);
  act(() => commands[1].run());
  expect(log).toEqual(['model']);
  act(() => commands[0].run());
  act(() => commands[1].run());
  expect(log).toEqual(['model']);
  act(() => view.rerender(<Workspace settled />));
  expect(log).toEqual(['model', 'undo', 'model']);
});

it('does nothing for a held gesture on an object no longer mounted, and runs one whose object is', () => {
  const log: string[] = [];
  const stops: Record<string, StudioCommand> = {};
  function Row({ job }: { job: string }) {
    stops[job] = bindStudioCommand('stop', () => log.push(job), { instance: job });
    return null;
  }
  function Workspace({ settled, jobs }: { settled: boolean; jobs: readonly string[] }) {
    useHeldGestures(settled, false);
    return jobs.map((job) => <Row key={job} job={job} />);
  }
  const view = render(<Workspace settled={false} jobs={['a', 'b']} />);
  act(() => stops.a.run());
  act(() => stops.b.run());
  act(() => view.rerender(<Workspace settled jobs={['b']} />));
  expect(log).toEqual(['b']);
});

it('resolves a held gesture from a closed menu among the commands its mounted source makes', () => {
  const log: string[] = [];
  let rename: StudioCommand | undefined;
  function Menu({ name }: { name: string }) {
    useCommandSource(() => bindStudioCommand('renameStep', () => log.push(name), { subject: 'train' }));
    return null;
  }
  function Workspace({ settled, menu }: { settled: boolean; menu: string | null }) {
    useHeldGestures(settled, false);
    return menu && <Menu name={menu} />;
  }
  const view = render(<Workspace settled={false} menu="first" />);
  // The open menu draws its items, and the gesture is made on one; the menu has closed when the workspace settles.
  act(() => { rename = bindStudioCommand('renameStep', () => log.push('first'), { subject: 'train' }); });
  act(() => rename!.run());
  act(() => view.rerender(<Workspace settled menu="second" />));
  expect(log).toEqual(['second']);
  act(() => view.rerender(<Workspace settled={false} menu="second" />));
  act(() => rename!.run());
  act(() => view.rerender(<Workspace settled menu={null} />));
  expect(log).toEqual(['second']);
});

it('outside a workspace, holds a gesture made while a request is in flight and runs it once the request is done', async () => {
  vi.useFakeTimers();
  const log: string[] = [];
  let stop: StudioCommand | undefined;
  let finish!: () => void;
  let request!: Promise<void>;
  function Row() {
    const [pending, setPending] = useState(false);
    stop = bindStudioCommand('stop', () => log.push('stop'), { instance: 'job' });
    request ??= holdWhile(async () => {
      await new Promise<void>((resolve) => { finish = resolve; });
      setPending(!pending);
    });
    return null;
  }
  render(<Row />);
  act(() => stop!.run());
  expect(log).toEqual([]);
  await act(async () => {
    finish();
    await request;
  });
  await act(() => vi.runAllTimersAsync());
  expect(log).toEqual(['stop']);
  vi.useRealTimers();
});

describe('namedRunOf', () => {
  const row = { key: { variant: 'default', step: 'train', row: 'default' } };
  it('is pending, not absent, while the shown plan is of another revision', () => {
    expect(namedRunOf(row, false, false)).toBe(pendingRun);
    expect(namedRunOf(undefined, false, false)).toBe(pendingRun);
  });
  it('is pending, not absent, while the step is pending in the saved revision\'s plan', () => {
    expect(namedRunOf(undefined, true, true)).toBe(pendingRun);
  });
  it('is the row\'s run, or none, once the step has compiled in the saved revision\'s plan', () => {
    expect(namedRunOf(row, true, false)).toEqual(row.key);
    expect(namedRunOf(undefined, true, false)).toBeUndefined();
  });
});

describe('an edit on a pending run', () => {
  const drawn = { variant: 'default', step: 'train', row: 'default' };
  /** A workspace whose step is pending until `arrive` gives the runs the saved revision names. */
  function pendingPlan() {
    let named: readonly (typeof drawn)[] | undefined;
    function Workspace({ compiled }: { compiled: boolean }) {
      useHeldGestures(true, false, () => compiled ? 'known' : 'pending');
      return null;
    }
    const view = render(<Workspace compiled={false} />);
    return {
      heldRun: heldRunOf(() => named ?? []),
      arrive(runs: readonly (typeof drawn)[]) {
        named = runs;
        act(() => view.rerender(<Workspace compiled />));
      },
    };
  }

  it('leaves the control enabled on the drawn run', () => {
    expect(editedRun(pendingRun, drawn)).toEqual(drawn);
    expect(editedRun(pendingRun, undefined)).toBeUndefined();
  });
  it('is applied once, after the step arrives, to the run the saved revision names', async () => {
    const plan = pendingPlan();
    const applied: unknown[] = [];
    const edit = plan.heldRun(drawn).then((run) => { applied.push(run); });
    await Promise.resolve();
    expect(applied).toEqual([]);
    plan.arrive([{ ...drawn, row: 'other' }, drawn]);
    await edit;
    expect(applied).toEqual([drawn]);
  });
  it('is applied to no run when the saved revision has none of its key', async () => {
    const plan = pendingPlan();
    const edit = plan.heldRun(drawn);
    plan.arrive([{ ...drawn, row: 'other' }]);
    expect(await edit).toBeUndefined();
  });
});
