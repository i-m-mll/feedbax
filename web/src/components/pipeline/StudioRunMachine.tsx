import { Monitor } from 'lucide-react';
import { useEffect, useId, type ReactNode } from 'react';
import { studioDateTime, studioDuration, studioFormat, studioMachineStatus, studioMoney, studioName, studioOpeningStep, studioRunStatus, studioUnit } from '@/components/activity/studioVocabulary';
import { Button } from '@/components/ui/Button';
import type { BarControl } from '@/components/ui/CommandBar';
import { Dialog } from '@/components/ui/Dialog';
import { MenuGroup, MenuGroupLabel, MenuRadioGroup, MenuRadioItem } from '@/components/ui/Menu';
import { Select } from '@/components/ui/Select';
import { StatusMark, type MachineMarkStatus } from '@/components/ui/StatusMark';
import { humanizeLabel } from '@/components/values/humanizeLabel';
import type { ExecutionTargets, LongReason, StudioMachineQuote, StudioRemoteSession, TargetOption } from '@/generated/studioContracts';
import { useStudioJobs } from '@/hooks/useStudioJobs';
import { StudioName, studioLabel, studioTip } from '@/help/StudioName';
import { helpAttributes, type HelpId } from '@/help/studioHelp';
import type { StudioNameId } from '@/components/activity/studioVocabulary';

interface MachineProps {
  catalog?: ExecutionTargets;
  value?: string;
  disabled: boolean;
  onChange: (value: string) => void;
  /** Hears whether the choices are shown, which read the machines. */
  onShown: (shown: boolean) => void;
}

type MachineState = 'ready' | 'queued' | 'opening' | 'closing' | 'unreachable' | 'off';

const machineMarks = {
  ready: undefined, queued: 'busy', opening: 'busy', closing: 'busy', unreachable: 'unreachable', off: 'off',
} as const satisfies Record<MachineState, MachineMarkStatus | undefined>;

const busyStates: readonly MachineState[] = ['opening', 'queued', 'closing'];

interface MachineChoice {
  value: string;
  label: string;
  help?: HelpId;
  state: MachineState;
  /** The opening step or the reason, when there is one. */
  detail?: string;
  disabled: boolean;
}

function profileState(profileId: string, availability: TargetOption['availability'], sessions: readonly StudioRemoteSession[]) {
  if (availability.state === 'no_account') return { state: 'off' as const, detail: studioName('runpodAccount') };
  if (availability.state !== 'ready') return { state: availability.state, detail: availability.reason };
  const mine = sessions.filter((session) => session.profile === profileId);
  const session = busyStates.map((state) => mine.find((candidate) => candidate.state === state)).find(Boolean);
  if (!session) return { state: 'ready' as const };
  const step = session.state === 'opening' ? session.opening_observations?.at(-1)?.step : undefined;
  return { state: session.state as MachineState, detail: step && studioOpeningStep(step) };
}

function useMachineChoices({ catalog, value }: Pick<MachineProps, 'catalog' | 'value'>) {
  const sessions = useStudioJobs().data?.sessions
    .filter((session): session is StudioRemoteSession => 'profile' in session) ?? [];
  const local = catalog?.default ?? 'local';
  const selection = value ?? local;
  const known = catalog?.targets.some(({ profile }) => profile.id === selection);
  const items: MachineChoice[] = [
    ...catalog?.targets.map(({ profile, availability }) => ({
      value: profile.id, label: profile.label, disabled: availability.state !== 'ready',
      ...profileState(profile.id, availability, sessions),
    })) ?? [{ value: local, ...studioLabel('thisMac'), state: 'ready' as const, disabled: false }],
    ...selection !== local && !known ? [{ value: selection, label: selection, state: 'off' as const, disabled: true }] : [],
  ];
  return { selection, items, current: items.find((item) => item.value === selection) };
}

function MachineMark({ state, detail }: Pick<MachineChoice, 'state' | 'detail'>) {
  const mark = machineMarks[state];
  if (!mark) return null;
  const word = studioMachineStatus(state);
  return <StatusMark status={mark} label={word} tip={detail ? `${word} · ${detail}` : word} />;
}

function StudioRunMachine({ catalog, value, disabled, onChange, onShown }: MachineProps) {
  const { selection, items, current } = useMachineChoices({ catalog, value });
  const id = useId();
  const described = current && current.state !== 'ready';
  return <div className="flex shrink-0" {...studioTip('machine')}>
    <Select value={selection} disabled={disabled} aria-label={studioName('machine')}
      aria-describedby={described ? id : undefined} className="max-w-48"
      leading={<Monitor aria-hidden="true" />} onValueChange={onChange} onOpenChange={onShown}
      items={items.map((item) => ({ ...item, mark: <MachineMark {...item} /> }))} />
    {described && <span id={id} className="sr-only">
      {[studioMachineStatus(current.state), current.detail].filter(Boolean).join(' · ')}
    </span>}
  </div>;
}

function StudioRunMachineMenu({ catalog, value, disabled, onChange, onShown }: MachineProps) {
  const { selection, items } = useMachineChoices({ catalog, value });
  useEffect(() => {
    onShown(true);
    return () => onShown(false);
  }, [onShown]);
  return <MenuGroup>
    <MenuGroupLabel><StudioName id="machine" /></MenuGroupLabel>
    <MenuRadioGroup value={selection} onValueChange={(next: string) => onChange(next)} disabled={disabled}>
      {items.map((item) => <MenuRadioItem key={item.value} value={item.value} disabled={item.disabled}
        mark={<MachineMark {...item} />}><span {...helpAttributes(item.help)}>{item.label}</span></MenuRadioItem>)}
    </MenuRadioGroup>
  </MenuGroup>;
}

/** The Machine picker as a bar entry: a select in the bar, a group of choices in its trailing menu. */
export function studioRunMachineControl(props: MachineProps): BarControl {
  return { id: 'machine', bar: <StudioRunMachine {...props} />, menu: <StudioRunMachineMenu {...props} /> };
}

function valueLabel(value: unknown) {
  return typeof value === 'string' ? value : JSON.stringify(value);
}

export function StudioMachineApproval({ quote, busy, error, onApprove, onCancel }: {
  quote: StudioMachineQuote;
  busy: boolean;
  error?: string;
  onApprove: () => void;
  onCancel: () => void;
}) {
  const status = studioRunStatus(quote.status);
  const rate = studioMoney(quote.hourly_microusd);
  const values: [StudioNameId, ReactNode][] = [
    ['machine', quote.machine],
    ['resources', <dl>
      {Object.entries(quote.resources).map(([key, value]) => (
        <div key={key} className="flex flex-wrap gap-x-2">
          <dt>{humanizeLabel(key)}</dt><dd>{valueLabel(value)}</dd>
        </div>
      ))}
    </dl>],
    ['hourlyRate', rate],
    ['runs', <ol className="list-decimal ps-5">
      {quote.rows.map(({ key, label, axes }) => (
        <li key={JSON.stringify(key)}>
          {label}
          {Object.entries(axes).map(([axis, value]) => <span key={axis} className="ms-2 text-shell-muted">
            {axis} {valueLabel(value)}
          </span>)}
        </li>
      ))}
    </ol>],
    ['costCeiling', studioMoney(quote.ceiling_microusd)],
    ['expiry', <time dateTime={new Date(quote.expires_at_ms).toISOString()}>
      {studioDateTime(quote.expires_at_ms)}
    </time>],
    ['idleTimeout', quote.idle_timeout_seconds === null
      ? studioName('noIdleTimeout') : `${quote.idle_timeout_seconds} ${studioUnit('second')}`],
    ['atExpiry', studioName('undownloadedResultsDestroyed')],
    ['idleWithResults', `${studioName(quote.idle_with_results)} · ${rate}/h`],
  ];
  return <RunConfirmation heading={status} values={values} busy={busy} error={error}
    action="approve" onConfirm={onApprove} onCancel={onCancel} />;
}

const longReasonText = {
  last_run: 'lastRunTook', other_run: 'otherRunTook', failed: 'lastAttemptFailed', interrupted: 'lastAttemptInterrupted',
} as const satisfies Record<Exclude<LongReason['cause'], 'train'>, Parameters<typeof studioFormat>[0]>;

/** The long runs a Run would start beside its targets, on This Mac, with why each is long. */
export function StudioLongRunConfirmation({ runs, busy, error, onStart, onCancel }: {
  runs: readonly {
    readonly id: string; readonly label: string; readonly lastSeconds?: number; readonly reason?: LongReason;
  }[];
  busy: boolean;
  error?: string;
  onStart: () => void;
  onCancel: () => void;
}) {
  const values: [StudioNameId, ReactNode][] = [
    ['machine', <StudioName id="thisMac" />],
    ['runs', <ol className="list-decimal ps-5">
      {runs.map(({ id, label, lastSeconds, reason }) => <li key={id} data-run-id={id}>
        {label}
        <span className="ms-2 text-shell-muted">
          {reason && reason.cause !== 'train' ? studioFormat(longReasonText[reason.cause], { duration: studioDuration(reason.seconds ?? 0) })
            : lastSeconds === undefined ? studioFormat('notRunBefore')
              : studioFormat('lastRunTook', { duration: studioDuration(lastSeconds) })}
        </span>
      </li>)}
    </ol>],
  ];
  return <RunConfirmation heading={studioName('startLongRuns')} values={values} busy={busy} error={error}
    action="start" onConfirm={onStart} onCancel={onCancel} />;
}

function RunConfirmation({ heading, values, busy, error, action, onConfirm, onCancel }: {
  heading: string;
  values: readonly [StudioNameId, ReactNode][];
  busy: boolean;
  error?: string;
  action: StudioNameId;
  onConfirm: () => void;
  onCancel: () => void;
}) {
  return <Dialog ariaLabel={heading} manageFocus onClose={onCancel}
    closeOnEscape={!busy} closeOnBackdrop={false}
    panelClassName="max-h-[90vh] w-[min(32rem,90vw)] overflow-auto">
    <h2 className="font-semibold">{heading}</h2>
    <dl className="my-3 space-y-2 text-sm">
      {values.map(([name, value]) => <div key={name} className="grid grid-cols-[9rem_minmax(0,1fr)] gap-2">
        <dt className="font-medium"><StudioName id={name} /></dt><dd className="break-words">{value}</dd>
      </div>)}
    </dl>
    {error && <p className="text-shell-status-failure" role="alert">{error}</p>}
    <div className="mt-3 flex justify-end gap-2">
      <Button data-dialog-autofocus onClick={onCancel} disabled={busy}><StudioName id="cancel" /></Button>
      <Button variant="primary" onClick={onConfirm} disabled={busy}><StudioName id={action} /></Button>
    </div>
  </Dialog>;
}
