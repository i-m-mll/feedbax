import { studioName, studioRunReason, studioRunStatus } from '@/components/activity/studioVocabulary';
import { StatusMark, UnreadStatus } from '@/components/ui/StatusMark';
import { Button } from '@/components/ui/Button';
import { Table, TableCell, TableHeaderCell, TableRow, TableRowHeader } from '@/components/ui/Table';
import type { ShownRequest } from './shownPlan';
import { resultSize } from './resultKeeping';

/** A request's member id, which tells it apart among its element's requests. */
export function requestMember(request: ShownRequest) {
  return JSON.stringify(Object.entries(request.labels ?? {}));
}

/** The requests of an element that maps over labels, one row each by its label values, as a step's runs are listed. */
export function ElementRequests({ requests, selected, onSelect }: {
  requests: readonly ShownRequest[];
  selected?: string;
  onSelect(member: string | undefined): void;
}) {
  const labels = [...new Set(requests.flatMap((request) => Object.keys(request.labels ?? {})))];
  const mark = { least: '1.75rem', greatest: '1.75rem' };
  return <Table aria-label={studioName('runs')} held={1}
    columns={[mark, ...labels.map(() => ({ least: '6rem' })), mark, { least: '4rem' }]}>
    <thead><tr>
      <TableHeaderCell />
      {labels.map((label) => <TableHeaderCell key={label}>{label}</TableHeaderCell>)}
      <TableHeaderCell />
      <TableHeaderCell>{studioName('resultSize')}</TableHeaderCell>
    </tr></thead>
    <tbody>{requests.map((request, index) => {
      const member = requestMember(request);
      const lit = member === selected;
      const values = labels.map((label) => request.labels?.[label] ?? '');
      return <TableRow key={member} selected={lit}>
        <TableRowHeader className="pl-1 pr-2 text-right">
          <Button variant="bare" size="content" pressed={lit}
            className="w-full justify-end rounded-row tabular-nums text-shell-muted"
            onClick={() => onSelect(lit ? undefined : member)}>
            {index + 1}<span className="sr-only"> {values.join(' ')}</span>
          </Button>
        </TableRowHeader>
        {values.map((value, column) => <TableCell key={labels[column]}>{value}</TableCell>)}
        <TableCell>{!request.status ? <UnreadStatus /> : <StatusMark status={request.status} label={studioRunStatus(request.status)}
          tip={request.reason ? studioRunReason({ reason: request.reason }) : undefined} />}</TableCell>
        <TableCell data-result-size className="tabular-nums">{request.result ? resultSize(request.result) : ''}</TableCell>
      </TableRow>;
    })}</tbody>
  </Table>;
}
