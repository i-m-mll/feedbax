import { useQuery } from '@tanstack/react-query';
import { plannedOutputs, resultOutputs } from '@/api/resultKeeping';
import { RegionSkeleton, StudioRegion, studioReadState } from '@/components/activity/StudioRegion';
import { studioAccessibleName, studioBytes, studioName } from '@/components/activity/studioVocabulary';
import { CommandContextMenu } from '@/components/pipeline/CommandContextMenu';
import { Checkbox } from '@/components/ui/Checkbox';
import { Section } from '@/components/ui/Section';
import { Table, TableCell, TableHeaderCell, TableRow, TableRowHeader } from '@/components/ui/Table';
import type { StudioPlannedOutput, StudioResultOutput, StudioSavedTrainKey } from '@/generated/studioContracts';
import { StudioName } from '@/help/StudioName';
import { commandTip, type StudioCommand } from '@/features/projectWindow/studioCommands';

/** An Evaluate output's name as Plan labels it; `summary`, which has no label, is the run's totals. */
export function outputName(output: Pick<StudioPlannedOutput, 'label'>) {
  return output.label ?? studioName('runTotals');
}

/** The outputs of Evaluate step `step` at `revision`, read while the step is shown; undefined until they are first read. */
export function usePlannedOutputs(project: string, revision: string | undefined, variant: string | null, step: string | undefined) {
  const read = useQuery({
    queryKey: ['planned-outputs', project, revision, variant, step],
    queryFn: ({ signal }) => plannedOutputs(project, { revision: revision!, variant: variant!, step: step! }, signal),
    enabled: !!revision && !!variant && !!step, staleTime: Infinity,
    // An edit's new revision keeps the step's outputs on screen until they are read again.
    placeholderData: (previous, query) => query?.queryKey[3] === variant && query.queryKey[4] === step ? previous : undefined,
  });
  return read.data?.outputs;
}

/** The commands on one output of an Evaluate step: Keep Result or Stop Keeping Result, then Remove Kept Result. */
export interface OutputCommands {
  keep: StudioCommand;
  removeKept?: StudioCommand;
}

const column = { least: '4rem', greatest: '16rem' };

/**
 * The list of an Evaluate step's outputs: each output with the bytes its runs will make of it, whether the project keeps
 * it, and the steps that read it, as far as their rows are shown.
 */
export function OutputList({ outputs, readers, commands }: {
  outputs: readonly StudioPlannedOutput[];
  readers(output: string): readonly string[];
  commands(output: StudioPlannedOutput): OutputCommands;
}) {
  return <Section level="group" name={studioName('outputs')} help="outputs">
    <ul aria-label={studioName('outputs')} className="grid gap-px text-sm">{outputs.map((output) => {
      const { keep, removeKept } = commands(output);
      const listed = [keep, ...removeKept ? [removeKept] : []];
      const read = readers(output.name);
      return <CommandContextMenu key={output.name} commands={() => listed} trigger={
        <li data-output={output.name} data-field={`keep:${output.name}`} className="grid grid-cols-[auto_minmax(0,1fr)_auto] items-center gap-x-2 py-0.5">
          <span className="flex" {...commandTip(keep)}>
            <Checkbox aria-label={studioAccessibleName('keep', outputName(output))} checked={output.kept}
              disabled={!keep.enabled} onCheckedChange={() => keep.run()} />
          </span>
          <span className="truncate">{outputName(output)}</span>
          <span data-size className="tabular-nums text-shell-muted">{studioBytes(output.size_bytes)}</span>
          <span className="col-span-2 col-start-2 flex min-w-0 gap-1 text-shell-muted">
            <span data-custody className="shrink-0"><StudioName id={output.kept ? 'kept' : 'notKept'} /></span>
            {read.length > 0 && <>{'·'}<span data-readers className="truncate">{read.join(', ')}</span></>}
          </span>
        </li>} />;
    })}</ul>
  </Section>;
}

const custodyName = { kept: 'kept', not_kept: 'notKept', held: 'heldOutput' } as const satisfies Record<StudioResultOutput['custody'], string>;

/**
 * The outputs of an Evaluate run's current result, read when shown: each with the bytes it recorded, whether it is
 * kept, not kept or held, and the steps that read it. `labels` are the step's outputs as Plan names them.
 */
export function ResultOutputs({ project, run, request, labels, stepLabel }: {
  project: string;
  run: StudioSavedTrainKey;
  /** What the shown result is, so that another result or revision is read again. */
  request: string;
  labels: readonly StudioPlannedOutput[];
  stepLabel(step: string): string;
}) {
  const read = useQuery({
    queryKey: ['result-outputs', project, run.variant, run.step, run.row, request],
    queryFn: ({ signal }) => resultOutputs(project, { key: run }, signal),
  });
  const named = new Map(labels.map((output) => [output.name, output]));
  const data = read.data;
  return <Section level="group" name={studioName('outputs')} help="outputs" bodyClassName="grid gap-2">
    <StudioRegion state={studioReadState('outputs', data, read.error, () => { void read.refetch(); })}
      skeleton={<RegionSkeleton className="h-24" />}>
      {data && <Table aria-label={studioName('outputs')} held={1} columns={[column, column, column, column]}>
        <thead><tr>
          <TableHeaderCell><StudioName id="output" /></TableHeaderCell>
          <TableHeaderCell><StudioName id="resultSize" /></TableHeaderCell>
          <TableHeaderCell><StudioName id="keep" /></TableHeaderCell>
          <TableHeaderCell><StudioName id="readers" /></TableHeaderCell>
        </tr></thead>
        <tbody>{data.outputs.map((output) => {
          const planned = named.get(output.name);
          if (!planned) throw new Error(`The plan of the result's request lists no output ${output.name}.`);
          return <TableRow key={`${output.role}/${output.name}`} data-output={output.name}>
            <TableRowHeader>{outputName(planned)}</TableRowHeader>
            <TableCell className="tabular-nums">{studioBytes(output.size_bytes)}</TableCell>
            <TableCell data-custody><StudioName id={custodyName[output.custody]} /></TableCell>
            <TableCell data-readers>{output.read_by.map(stepLabel).join(', ')}</TableCell>
          </TableRow>;
        })}</tbody>
      </Table>}
    </StudioRegion>
  </Section>;
}
