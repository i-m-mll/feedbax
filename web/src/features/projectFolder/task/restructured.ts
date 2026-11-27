import type { StoredCell, StoredTaskDocument, TaskStructureChange } from '@/generated/studioContracts';

/**
 * `task` with `changes` made as the service makes them (`feedbax/tasks/structure.py`), for the changes the grid draws
 * before the service answers: a span, an absent cell, a rename and a signal's move. Any other change leaves the task as
 * it is until the service's answer arrives.
 */
export function restructured(task: StoredTaskDocument, changes: readonly TaskStructureChange[]): StoredTaskDocument {
  return changes.reduce(restructure, task);
}

function restructure(task: StoredTaskDocument, change: TaskStructureChange): StoredTaskDocument {
  switch (change.op) {
    case 'set_span': {
      const signal = task.signals[change.signal];
      const cells = signal && spanned(Object.keys(task.epochs), signal.cells, change.cell, change.first_epoch, change.last_epoch);
      return cells ? { ...task, signals: { ...task.signals, [change.signal]: { ...signal, cells } } } : task;
    }
    case 'absent': {
      const signal = task.signals[change.signal];
      if (!signal?.cells[change.cell]) return task;
      const { [change.cell]: _, ...cells } = signal.cells;
      return { ...task, signals: { ...task.signals, [change.signal]: { ...signal, cells } } };
    }
    case 'rename': {
      if (change.member === 'variable') return task;
      const field = change.member === 'epoch' ? 'epochs' : 'signals';
      const members: Record<string, { label: string }> = task[field];
      const item = members[change.id];
      const peers = [...Object.entries(members), ...field === 'signals' ? Object.entries(task.variables) : []];
      if (!item || peers.some(([id, peer]) => id !== change.id && peer.label === change.name)) return task;
      return { ...task, [field]: { ...members, [change.id]: { ...item, label: change.name } } };
    }
    case 'move': {
      if (change.member !== 'signal' || !task.signals[change.id]) return task;
      const rest = Object.entries(task.signals).filter(([id]) => id !== change.id);
      rest.splice(change.index, 0, [change.id, task.signals[change.id]]);
      return { ...task, signals: Object.fromEntries(rest) };
    }
    default:
      return task;
  }
}

/** A signal's cells once `cell` spans `first` to `last`: a cell it overlaps keeps what lies before, else after, it. */
function spanned(order: readonly string[], cells: Record<string, StoredCell>, cell: string, first: string, last: string) {
  if (!cells[cell] || !order.includes(first) || !order.includes(last)) return undefined;
  const [from, to] = [order.indexOf(first), order.indexOf(last)].sort((a, b) => a - b);
  const kept: [string, StoredCell][] = [];
  for (const [id, each] of Object.entries(cells)) {
    if (id === cell) {
      kept.push([id, { ...each, first_epoch: order[from], last_epoch: order[to] }]);
      continue;
    }
    const covered = order.map((_, at) => at).filter((at) => at >= order.indexOf(each.first_epoch) && at <= order.indexOf(each.last_epoch));
    const before = covered.filter((at) => at < from);
    const left = before.length ? before : covered.filter((at) => at > to);
    if (left.length) kept.push([id, { ...each, first_epoch: order[left[0]], last_epoch: order[left[left.length - 1]] }]);
  }
  return Object.fromEntries(kept.sort(([, a], [, b]) => order.indexOf(a.first_epoch) - order.indexOf(b.first_epoch)));
}
