import { refusalText, studioBytes, studioName } from '@/components/activity/studioVocabulary';
import { Button } from '@/components/ui/Button';
import type { KeptOutput, NoSpace } from '@/generated/studioContracts';
import { commandTip, type StudioCommand } from '@/features/projectWindow/studioCommands';

/** An output a space refusal names, by its label: an Evaluate output's own, or the node's that makes it. */
export function keptOutputName(output: KeptOutput) {
  const named = output.label ?? (output.at.part?.part === 'analysis' ? output.at.part.name : undefined);
  if (named === undefined) throw new Error(`A space refusal names output ${output.output} by no label.`);
  return named;
}

/**
 * A step's refusal for space, stated once, and each output it names that only other steps read: its label, its step
 * and its size, drawn by the command that shows its Keep.
 */
export function SpaceRefusal({ refusal, stepName, show }: {
  refusal: NoSpace;
  stepName(id: string): string;
  show(output: KeptOutput): StudioCommand;
}) {
  return <section data-refusal={refusal.code} className="grid gap-1">
    <p className="px-control-inline py-1">
      {refusalText(refusal, (named) => typeof named === 'string' || !named.step ? '' : stepName(named.step))}
    </p>
    <ul aria-label={studioName('outputs')}>{(refusal.outputs ?? []).map((output) => {
      const command = show(output);
      return <li key={JSON.stringify([output.at, output.output])}>
        <Button variant="ghost" size="content" className="block w-full rounded-control px-control-inline py-1 text-left"
          {...commandTip(command)} onClick={command.run}>
          <span className="font-medium">{keptOutputName(output)}</span>
          {' · '}{stepName(output.at.step!)}{' · '}<span className="tabular-nums">{studioBytes(output.size)}</span>
        </Button>
      </li>;
    })}</ul>
  </section>;
}
