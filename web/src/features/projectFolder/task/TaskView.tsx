import type { ReactNode } from 'react';
import { studioName, type StudioNameId } from '@/components/activity/studioVocabulary';
import { Table, TableCell, TableHeaderCell, TableRow, TableRowHeader } from '@/components/ui/Table';
import { ValueField } from '@/components/values/ValueField';
import type { TaskPythonView } from './taskModel';
import { StudioName } from '@/help/StudioName';

function TaskSection({ name, children }: { name: StudioNameId; children: ReactNode }) {
  return <section aria-label={studioName(name)} className="grid min-w-0 gap-1">
    <h3 className="flex h-row items-center text-sm font-medium text-shell-muted"><StudioName id={name} /></h3>
    {children}
  </section>;
}

/** A task document's view: Variables, the Sets the trials use, the grid of epochs and signals, then the validation trials. */
export function TaskDocumentBody({ variables, sets, grid, trials }: {
  variables: ReactNode; sets?: ReactNode; grid?: ReactNode; trials?: ReactNode;
}) {
  return <div className="grid min-w-0 gap-5 pb-4">
    <TaskSection name="variables">{variables}</TaskSection>
    {sets && <TaskSection name="sets">{sets}</TaskSection>}
    {grid && <TaskSection name="epochs">{grid}</TaskSection>}
    {trials && <TaskSection name="validationTrials">{trials}</TaskSection>}
  </div>;
}

/** A Python task: a form over its parameters, and the signals it declares. */
export function TaskPythonBody({ view }: { view: TaskPythonView }) {
  return <div className="grid max-w-2xl gap-5 pb-4">
    <TaskSection name="parameters">
      <div className="grid max-w-md gap-1">{view.parameters.map((field) => <ValueField key={field.id} model={field} />)}</div>
    </TaskSection>
    <TaskSection name="signals">
      <Table aria-label={studioName('signals')} held={1} columns={[{ least: '5rem', greatest: '16rem' }, { least: '8rem' }]}>
        <thead><tr>
          <TableHeaderCell scope="col"><StudioName id="name" /></TableHeaderCell>
          <TableHeaderCell scope="col"><StudioName id="type" /></TableHeaderCell>
        </tr></thead>
        <tbody>{view.signals.map((signal) => <TableRow key={signal.id}>
          <TableRowHeader className="font-mono">{signal.name}</TableRowHeader>
          <TableCell className="text-shell-muted">{signal.type}</TableCell>
        </TableRow>)}</tbody>
      </Table>
    </TaskSection>
  </div>;
}
