import { Plus, X } from 'lucide-react';
import { useId, useState, type ReactNode } from 'react';
import { studioAccessibleName, studioName, studioProblemDetail } from '@/components/activity/studioVocabulary';
import { IconButton } from '@/components/ui/Button';
import { FieldProblem } from '@/components/ui/FieldProblem';
import { FieldRow } from '@/components/ui/FieldRow';
import { NumberField } from '@/components/ui/NumberField';
import { Section } from '@/components/ui/Section';
import { TextField } from '@/components/ui/TextField';
import type { Guard, Refusal } from '@/generated/studioContracts';
import { bindStudioCommand, commandAttributes, type StudioCommand } from '@/features/projectWindow/studioCommands';

/** A guard a new one starts as: that the loss stays finite. */
const newGuard: Guard = { holds: 'finite(train_loss)' };

/** The Train step's guards and their commands; `edit` saves the whole list under the gesture's name. */
export function trainGuards({ stepId, guards, problems, edit }: {
  stepId: string;
  guards: readonly Guard[];
  /** The plan's Problems on this step. */
  problems: readonly Refusal[];
  /** Saves `next` as the step's guards; undefined when the step cannot be edited. */
  edit?: (name: string, next: readonly Guard[]) => void;
}) {
  const addGuard = bindStudioCommand('addGuard', () => edit?.(studioName('addGuard'), [...guards, newGuard]), {
    enabled: !!edit, instance: stepId,
  });
  const removeGuard = (index: number) => bindStudioCommand('removeGuard', () => edit?.(
    studioAccessibleName('removeGuard', guards[index].holds), guards.filter((_, at) => at !== index),
  ), { enabled: !!edit, subject: guards[index].holds, instance: JSON.stringify([stepId, index]) });
  const section = <Section level="group" name={studioName('guards')} help="guards" bodyClassName="grid gap-2"
    actions={<CommandIcon command={addGuard} icon={<Plus aria-hidden="true" />} />}>
    {guards.map((guard, index) => <GuardRows key={`${index}:${JSON.stringify(guard)}`} path={`guards.${index}`} guard={guard}
      remove={removeGuard(index)} problems={problems}
      change={edit && ((next) => edit(studioAccessibleName('holds', next.holds),
        guards.map((item, at) => at === index ? next : item)))} />)}
  </Section>;
  return { section, commands: [addGuard] };
}

function CommandIcon({ command, icon }: { command: StudioCommand; icon: ReactNode }) {
  return <IconButton label={command.label} icon={icon} {...commandAttributes(command)} disabled={!command.enabled}
    onClick={command.run} />;
}

/** One guard: its condition and the range of updates it holds over. */
function GuardRows({ path, guard, problems, change, remove }: {
  /** The guard's place in the step, as the plan's Problems name it. */
  path: string;
  guard: Guard;
  problems: readonly Refusal[];
  change?: (next: Guard) => void;
  remove: StudioCommand;
}) {
  const [shown, setShown] = useState(guard);
  const id = useId();
  const reason = (at: string) => {
    const problem = problems.find((item) => item.at?.path === at);
    return problem && studioProblemDetail(problem);
  };
  const own = reason(path);
  const holdsReason = reason(`${path}.holds`);
  const rangeReason = reason(`${path}.through`) ?? own;
  const commit = (next: Guard) => {
    const { from, through, ...rest } = next;
    const stored: Guard = { ...rest, ...from != null && from > 1 && { from }, ...through != null && { through } };
    if (!change || !stored.holds.trim() || JSON.stringify(stored) === JSON.stringify(guard)) setShown(guard);
    else change(stored);
  };
  return <div className="grid gap-1">
    <FieldRow label={studioName('holds')} help="holds" htmlFor={id}
      actions={<CommandIcon command={remove} icon={<X aria-hidden="true" />} />}>
      <TextField id={id} value={shown.holds} readOnly={!change} invalid={!!holdsReason} className="font-mono"
        trailing={holdsReason && <FieldProblem reason={holdsReason} />}
        onValueChange={(holds) => setShown({ ...shown, holds })}
        onBlur={() => commit(shown)}
        onKeyDown={(event) => { if (event.key === 'Enter') event.currentTarget.blur(); }} />
    </FieldRow>
    {(['from', 'through'] as const).map((field) => <FieldRow key={field} label={studioName(field)} help={field}>
      <NumberField aria-label={studioAccessibleName(field, guard.holds)} value={shown[field] ?? null} min={1} step={1}
        readOnly={!change} invalid={!!rangeReason}
        trailing={field === 'through' && rangeReason && <FieldProblem reason={rangeReason} />}
        onValueChange={(value) => setShown({ ...shown, [field]: value })}
        onValueCommitted={(value) => commit({ ...shown, [field]: value })} />
    </FieldRow>)}
  </div>;
}
