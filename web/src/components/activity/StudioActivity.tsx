import clsx from 'clsx';
import { bindStudioCommand, commandAttributes, jobAllowsCommand } from '@/features/projectWindow/studioCommands';
import { holdWhile } from '@/features/projectWindow/heldGestures';
import { useEffect, useId, useRef, useState, type PropsWithChildren } from 'react';
import {
  addRunPodMachine, changeStudioMachineSpending, checkRunPodAccount, closeStudioMachine, connectRunPodAccount,
  disconnectRunPodAccount, fetchRunPodMachineOffers, sendRunPodEmailCode,
} from '@/api/jobs';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { Table, TableCell, TableHeaderCell, TableRow } from '@/components/ui/Table';
import { statusCounted, uncountedRun } from '@/components/ui/StatusMark';
import type {
  RunPodAccountCandidate, RunPodAccountConnected, RunPodAccountNone, RunPodAccountProblem, RunPodEmailCodeMethod,
  RunPodKeyMethod, RunPodMachineOffer, StudioActivityJob,
  StudioRemoteSession, StudioSpendingBudget, StudioSpendingEveryRun, StudioSpendingGrant,
} from '@/generated/studioContracts';
import { gpuComputeSlots } from '@/generated/studioContracts';
import {
  StudioJobsProvider, useMachinesShown, useStudioJobActions, useStudioJobs, useStudioJobsProject, useStudioUnreadableJobs,
} from '@/hooks/useStudioJobs';
import { RegionSkeleton, StudioRegion, StudioRegionBoundary, studioRegionIssue, type StudioRegionState } from './StudioRegion';
import { StudioRunInspector } from './StudioRunInspector';
import { isLive, StudioCollectionProgress, StudioRunProgress, StudioRunReason, StudioRunStatus } from './StudioRunStatus';
import {
  studioDateTime, studioDefinitionStatus, studioMachinePower, studioMachineStatus, studioMoney, studioName, studioOpeningStep, studioReason,
  studioRunFailure, studioRunPodProblem, studioStep, studioStock, studioBytes, type StudioResultState,
} from './studioVocabulary';

/** The state a finished job's result is in, where the window knows its validity. */
export type ActivityResultState = (job: StudioActivityJob) => StudioResultState | undefined;

export type ActivityRunName = (job: StudioActivityJob) => string | undefined;
import { Button, IconButton } from '@/components/ui/Button';
import { X } from 'lucide-react';
import { Section } from '@/components/ui/Section';
import { NumberField } from '@/components/ui/NumberField';
import { SegmentedControl } from '@/components/ui/SegmentedControl';
import { TextField } from '@/components/ui/TextField';
import { StudioName } from '@/help/StudioName';


const activityTime = (job: StudioActivityJob) => job.ended_at_ms ?? job.submitted_at_ms;

function ActivityRun({
  job,
  label,
  selected,
  machine,
  resultState,
  onOpen,
  onClose,
}: {
  job: StudioActivityJob;
  label: string;
  selected: boolean;
  machine?: string;
  resultState?: StudioResultState;
  onOpen: () => Promise<boolean>;
  onClose: () => void;
}) {
  const actions = useStudioJobActions();
  const [pending, setPending] = useState(false);
  const [failure, setFailure] = useState<string | null>(null);
  const { Icon, tint, name } = studioStep(job.kind);
  const live = isLive(job);
  /** Who submitted the run, when it was not this Studio: a run from the command line says so. */
  const client = job.actor?.client === 'studio' ? undefined : job.actor ?? undefined;
  /** When the run ended, or while it is live, when it was submitted. */
  const time = activityTime(job);

  /** Runs a row's request; a command made on the row meanwhile is held until it is done. */
  const execute = (command: () => Promise<void>) => holdWhile(async () => {
    setPending(true);
    setFailure(null);
    try {
      await command();
    } catch (error) {
      setFailure(studioRegionIssue('run', error).reason);
    } finally {
      setPending(false);
    }
  });

  const acknowledge = async () => {
    if (!live && !job.seen) await actions.seen(job.job_id);
  };

  const open = () => execute(async () => {
    const opened = await onOpen();
    await acknowledge();
    if (opened) onClose();
  });

  const stop = (mode: 'checkpoint' | 'force') => execute(async () => {
    const result = await actions.stop([job.job_id], mode);
    const item = result.find(({ job_id }) => job_id === job.job_id);
    if (item?.error) setFailure(studioRunFailure(item.error));
  });

  const resume = () => execute(async () => { await actions.resume(job); });

  return (
    <li
      data-job={job.job_id}
      data-run-key={job.run_key}
      className={clsx('space-y-2 rounded-md border border-l-4 bg-shell-surface p-3 shadow-sm',
        !statusCounted(resultState ?? job.status) && uncountedRun)}
      style={{ borderLeftColor: tint }}
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <Button
          variant="bare"
          size="content"
          aria-current={selected ? 'true' : undefined}
          onClick={() => void open()}
          disabled={pending}
          className="min-w-0 flex-1 rounded-sm text-left hover:[&:not([data-disabled])]:underline"
        >
          <span className="flex items-center gap-1.5 text-xs font-medium text-shell-muted">
            <Icon aria-hidden="true" className="size-3.5 shrink-0" />
            {name}
          </span>
          <span className="block break-words font-medium">{label}</span>
        </Button>
        <div className="flex items-center gap-1">
          <StudioRunStatus status={resultState ?? job.status} />
          {!live && !job.seen && <ActivityDismiss job={job.job_id} onClick={() => void execute(acknowledge)} />}
        </div>
      </div>
      <time className="block text-xs tabular-nums text-shell-muted" dateTime={new Date(time).toISOString()}>
        {studioDateTime(time)}
      </time>
      {(client || machine) && (
        <dl className="flex flex-wrap gap-x-3 gap-y-1 text-xs text-shell-muted">
          {machine && <div className="flex gap-1"><dt><StudioName id="machine" /></dt><dd>{machine}</dd></div>}
          {client && <div className="flex gap-1">
            <dt><StudioName id="client" /></dt>
            <dd><StudioName id={client.client} /></dd>
          </div>}
          {client?.label && <div className="flex min-w-0 gap-1">
            <dt><StudioName id="label" /></dt>
            <dd className="min-w-0 break-words">{client.label}</dd>
          </div>}
        </dl>
      )}
      {job.earlier_definition && (
        <p className="text-xs font-medium text-shell-muted">{studioDefinitionStatus('earlier')}</p>
      )}
      <StudioRunReason job={job} />
      {job.status === 'running' && <StudioRunProgress progress={job.progress} runningSinceMs={job.running_since_ms} />}
      {job.status === 'collecting' && <StudioCollectionProgress progress={job.collection_progress} />}
      {failure && <p role="alert" className="text-xs text-shell-status-failure">{failure}</p>}
      <div className="flex flex-wrap gap-2">
        {jobAllowsCommand(job, 'stop') && (
          <ActivityCommand name="stop" job={job.job_id} onClick={() => void stop('checkpoint')} />
        )}
        {jobAllowsCommand(job, 'forceStop') && (
          <ActivityCommand name="forceStop" job={job.job_id} onClick={() => void stop('force')} />
        )}
        {jobAllowsCommand(job, 'resume') && (
          <ActivityCommand name="resume" job={job.job_id} onClick={() => void resume()} />
        )}
      </div>
    </li>
  );
}

function ActivityMachine({ machine }: { machine: StudioRemoteSession }) {
  const heading = useId();
  const actions = useStudioJobActions();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();
  const opening = machine.opening_observations ?? [];
  const currentStep = opening.at(-1);
  async function close() {
    setError(undefined);
    setBusy(true);
    try {
      await closeStudioMachine(machine.id);
      actions.refresh();
    } catch (cause) {
      setError(studioRegionIssue('machine', cause).reason);
    } finally {
      setBusy(false);
    }
  }
  return <section aria-labelledby={heading} className="space-y-2 rounded-md border border-shell-divider px-3 py-2 text-sm">
    <header className="flex items-baseline justify-between gap-2">
      <h3 id={heading} className="font-medium">{machine.name}</h3>
      <span className="text-shell-muted">{studioMachineStatus(machine.state)}</span>
    </header>
    {machine.state === 'opening' && currentStep && <p className="text-shell-muted">{studioOpeningStep(currentStep.step)}</p>}
    {machine.opening_failure && <p className="text-shell-muted">{machine.opening_failure}</p>}
    <dl className="grid grid-cols-[auto_1fr] gap-x-3">
      {machine.region && <><dt><StudioName id="region" /></dt><dd>{machine.region}</dd></>}
      <dt><StudioName id="hourlyRate" /></dt><dd>{studioMoney(machine.hourly_microusd)}</dd>
      <dt><StudioName id={machine.billed_cost_microusd != null ? 'billedCost' : 'estimatedCost'} /></dt>
      <dd>{studioMoney(machine.billed_cost_microusd ?? machine.estimated_cost_microusd)}</dd>
      <dt><StudioName id="costCeiling" /></dt><dd>{studioMoney(machine.ceiling_microusd)}</dd>
      <dt><StudioName id="closesAt" /></dt><dd>{studioDateTime(machine.closes_at_ms)}</dd>
      {machine.idle_since_ms !== null && <><dt><StudioName id="idleSince" /></dt><dd>{studioDateTime(machine.idle_since_ms)}</dd></>}
      {machine.state === 'unreachable' && machine.power_state && <>
        <dt><StudioName id="power" /></dt><dd>{studioMachinePower(machine.power_state)}</dd>
      </>}
      {machine.provider_observed_at_ms != null && <>
        <dt><StudioName id="providerChecked" /></dt><dd>{studioDateTime(machine.provider_observed_at_ms)}</dd>
      </>}
      <dt><StudioName id="runs" /></dt><dd>{machine.job_ids.length}</dd>
    </dl>
    {opening.length > 0 && <Section level="group" name={studioName('openingHistory')} help={'openingHistory'} defaultOpen={false}>
      <ol className="list-disc ps-5">
        {opening.map(({ step, observed_at_ms }, index) => <li key={index}>
          {studioOpeningStep(step)} · {studioDateTime(observed_at_ms)}
        </li>)}
      </ol>
    </Section>}
    {error && <p role="alert">{error}</p>}
    <Button disabled={!machine.can_close || busy} onClick={() => void close()}><StudioName id="close" /></Button>
  </section>;
}

/** A time as a `datetime-local` input's value, in this Mac's time zone. */
function localInputTime(epochMs: number) {
  const date = new Date(epochMs);
  return new Date(epochMs - date.getTimezoneOffset() * 60_000).toISOString().slice(0, 16);
}

function ActivitySpending({ spending }: { spending: StudioSpendingEveryRun | StudioSpendingGrant }) {
  const heading = useId();
  const budgetId = useId();
  const endsId = useId();
  const actions = useStudioJobActions();
  const granted = spending.mode === 'budget' ? spending : undefined;
  const [mode, setMode] = useState(spending.mode);
  const [budget, setBudget] = useState(granted ? granted.budget_microusd / 1_000_000 : null);
  const [ends, setEnds] = useState(granted ? localInputTime(granted.expires_at_ms) : '');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();
  const endsMs = ends ? new Date(ends).getTime() : NaN;
  const change: StudioSpendingEveryRun | StudioSpendingBudget | undefined = mode === 'every_run'
    ? { mode }
    : budget !== null && budget > 0 && Number.isFinite(endsMs)
      ? { mode, budget_microusd: Math.round(budget * 1_000_000), expires_at_ms: endsMs }
      : undefined;
  const unchanged = change?.mode === 'every_run'
    ? spending.mode === 'every_run'
    : change !== undefined && granted !== undefined
      && change.budget_microusd === granted.budget_microusd && ends === localInputTime(granted.expires_at_ms);
  const ended = granted !== undefined && granted.expires_at_ms <= Date.now();
  async function apply() {
    if (!change) return;
    setError(undefined);
    setBusy(true);
    try {
      await changeStudioMachineSpending(change);
      actions.refresh();
    } catch (cause) {
      setError(studioRegionIssue('machineSpending', cause).reason);
    } finally {
      setBusy(false);
    }
  }
  return <section aria-labelledby={heading} className="space-y-2 rounded-md border border-shell-divider px-3 py-2 text-sm">
    <h3 id={heading} className="font-medium"><StudioName id="machineSpending" /></h3>
    {granted && <dl className="grid grid-cols-[auto_1fr] gap-x-3">
      <dt><StudioName id="budget" /></dt><dd>{studioMoney(granted.budget_microusd)}</dd>
      <dt><StudioName id="spent" /></dt><dd>{studioMoney(granted.spent_microusd)}</dd>
      <dt><StudioName id="heldSpending" /></dt><dd>{studioMoney(granted.held_microusd)}</dd>
      <dt><StudioName id={ended ? 'budgetEnded' : 'budgetEnds'} /></dt><dd>{studioDateTime(granted.expires_at_ms)}</dd>
    </dl>}
    <SegmentedControl
      aria-label={studioName('machineSpending')}
      value={mode}
      onValueChange={setMode}
      disabled={busy}
      items={[
        { value: 'every_run', label: studioName('approveEachRun'), help: 'approveEachRun' },
        { value: 'budget', label: studioName('approveUpToBudget'), help: 'approveUpToBudget' },
      ]}
    />
    {mode === 'budget' && <div className="grid grid-cols-[auto_1fr] items-center gap-x-3 gap-y-1">
      <label htmlFor={budgetId}><StudioName id="budget" /></label>
      <NumberField id={budgetId} value={budget} onValueChange={setBudget} min={0} step={1}
        format={{ style: 'currency', currency: 'USD' }} disabled={busy} />
      <label htmlFor={endsId}><StudioName id="budgetEnds" /></label>
      <TextField id={endsId} type="datetime-local" value={ends} disabled={busy} onValueChange={setEnds} />
    </div>}
    {error && <p role="alert">{error}</p>}
    <Button disabled={!change || unchanged || busy} onClick={() => void apply()}><StudioName id="applySpending" /></Button>
  </section>;
}

const microusd = (usd: number) => Math.round(usd * 1_000_000);

/** A form that adds a machine of a GPU type RunPod offers for the release: its hourly ceiling starts at the listed price. */
function ActivityAddMachine({ onDone }: { onDone(): void }) {
  const nameId = useId();
  const hourlyId = useId();
  const maximumId = useId();
  const slotsId = useId();
  const actions = useStudioJobActions();
  const queries = useQueryClient();
  const offers = useQuery({ queryKey: ['runpod-machine-offers'], queryFn: ({ signal }) => fetchRunPodMachineOffers(signal) });
  const [chosen, setChosen] = useState<RunPodMachineOffer>();
  const [label, setLabel] = useState('');
  const [hourly, setHourly] = useState<number | null>(null);
  const [maximum, setMaximum] = useState<number | null>(null);
  const [slots, setSlots] = useState<number | null>(gpuComputeSlots);
  const [refusal, setRefusal] = useState<string>();
  const [busy, setBusy] = useState(false);
  function choose(offer: RunPodMachineOffer) {
    setChosen(offer);
    setLabel(offer.name);
    setHourly(offer.hourly_microusd / 1_000_000);
    setMaximum(offer.hourly_microusd / 1_000_000);
  }
  const hourlyMicrousd = hourly === null ? undefined : microusd(hourly);
  const maximumMicrousd = maximum === null ? undefined : microusd(maximum);
  const ready = chosen && label.trim() && hourlyMicrousd !== undefined && hourlyMicrousd >= chosen.hourly_microusd
    && maximumMicrousd !== undefined && maximumMicrousd > 0
    && slots !== null && Number.isInteger(slots) && slots >= 1 && slots <= 64;
  async function add() {
    if (!ready) return;
    setRefusal(undefined);
    setBusy(true);
    try {
      await addRunPodMachine({
        label: label.trim(), gpu: chosen.gpu, hourly_microusd: hourlyMicrousd,
        ...maximumMicrousd === hourlyMicrousd ? {} : { maximum_microusd: maximumMicrousd },
        ...slots === gpuComputeSlots ? {} : { compute_slots: slots },
      });
      await queries.invalidateQueries({ queryKey: ['execution-targets'] });
      actions.refresh();
      onDone();
    } catch (cause) {
      setRefusal(studioRegionIssue('addMachine', cause).reason);
    } finally {
      setBusy(false);
    }
  }
  const noAccount = offers.data !== undefined && 'state' in offers.data;
  useEffect(() => {
    // The RunPod account item states that no account is connected; refreshing it shows that in place of this panel.
    if (!noAccount) return;
    actions.refresh();
    onDone();
  }, [noAccount, actions, onDone]);
  if (offers.isPending) return <RegionSkeleton />;
  if (offers.isError) return <div className="space-y-2">
    <p role="alert">{studioRegionIssue('addMachine', offers.error).reason}</p>
    <Button onClick={onDone}><StudioName id="cancel" /></Button>
  </div>;
  if ('state' in offers.data) return <RegionSkeleton />;
  return <form className="space-y-2" noValidate onSubmit={(event) => { event.preventDefault(); void add(); }}>
    <Table columns={[{ least: '8rem' }, { least: '4rem' }, { least: '5rem' }, { least: '4rem' }]} aria-label={studioName('addMachine')}>
      <thead><tr>
        <TableHeaderCell><StudioName id="gpuType" /></TableHeaderCell>
        <TableHeaderCell><StudioName id="gpuMemory" /></TableHeaderCell>
        <TableHeaderCell><StudioName id="hourlyRate" /></TableHeaderCell>
        <TableHeaderCell><StudioName id="stock" /></TableHeaderCell>
      </tr></thead>
      <tbody>{offers.data.offers.map((offer) => <TableRow key={offer.gpu} selected={offer.gpu === chosen?.gpu} tabIndex={0}
        onClick={() => choose(offer)} onKeyDown={(event) => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); choose(offer); } }}>
        <TableCell>{offer.name}</TableCell>
        <TableCell>{studioBytes(offer.memory_gb * 1_000_000_000)}</TableCell>
        <TableCell>{studioMoney(offer.hourly_microusd)}</TableCell>
        <TableCell>{studioStock(offer.stock)}</TableCell>
      </TableRow>)}</tbody>
    </Table>
    {chosen && <div className="grid grid-cols-[auto_1fr] items-center gap-x-3 gap-y-1">
      <label htmlFor={nameId}><StudioName id="machineName" /></label>
      <TextField id={nameId} value={label} maxLength={80} disabled={busy} onValueChange={setLabel} />
      <label htmlFor={hourlyId}><StudioName id="hourlyCeiling" /></label>
      <NumberField id={hourlyId} value={hourly} onValueChange={setHourly} min={chosen.hourly_microusd / 1_000_000} step={0.01}
        format={{ style: 'currency', currency: 'USD', maximumFractionDigits: 6 }} disabled={busy} />
      <label htmlFor={maximumId}><StudioName id="openingCeiling" /></label>
      <NumberField id={maximumId} value={maximum} onValueChange={setMaximum} min={0} step={0.01}
        format={{ style: 'currency', currency: 'USD', maximumFractionDigits: 6 }} disabled={busy} />
      <label htmlFor={slotsId}><StudioName id="runsAtOnce" /></label>
      <NumberField id={slotsId} value={slots} onValueChange={setSlots} min={1} max={64} step={1} disabled={busy} />
    </div>}
    <div className="flex flex-wrap gap-2">
      <Button type="submit" variant="primary" disabled={!ready || busy}><StudioName id="addMachine" /></Button>
      <Button disabled={busy} onClick={onDone}><StudioName id="cancel" /></Button>
    </div>
    {refusal && <p role="alert">{refusal}</p>}
  </form>;
}

/** RunPod's console page where a person creates API keys; the desktop app opens it in the default browser. */
const runpodKeysPage = 'https://console.runpod.io/user/settings';

/** A code-reached Problem that ends the attempt, so the next try starts by sending a new code. */
const attemptEnded = new Set<RunPodAccountProblem['problem']>(['code_locked', 'code_expired', 'sign_in_refused']);

function ActivityRunPodAccount({ account }: { account: RunPodAccountNone | RunPodAccountConnected }) {
  const heading = useId();
  const keyId = useId();
  const emailId = useId();
  const codeId = useId();
  const actions = useStudioJobActions();
  const [method, setMethod] = useState<'email_code' | 'api_key'>('email_code');
  const [key, setKey] = useState('');
  const [email, setEmail] = useState('');
  const [attempt, setAttempt] = useState<string>();
  const [code, setCode] = useState('');
  const [refusedEmail, setRefusedEmail] = useState<string>();
  const [candidate, setCandidate] = useState<RunPodAccountCandidate>();
  const [adding, setAdding] = useState(false);
  const [refusal, setRefusal] = useState<string>();
  const [busy, setBusy] = useState(false);
  async function act(step: () => Promise<RunPodAccountProblem | null | undefined>) {
    setRefusal(undefined);
    setBusy(true);
    try {
      const problem = await step();
      if (problem && problem.problem !== 'sign_in_refused') setRefusal(studioRunPodProblem(problem));
    } catch (cause) {
      setRefusal(studioRegionIssue('runpodAccount', cause).reason);
    } finally {
      setBusy(false);
    }
  }
  const check = (reach: RunPodKeyMethod | RunPodEmailCodeMethod) => act(async () => {
    const checked = await checkRunPodAccount(reach);
    if ('problem' in checked) {
      if (reach.method === 'email_code') {
        setCode('');
        if (attemptEnded.has(checked.problem)) setAttempt(undefined);
        if (checked.problem === 'sign_in_refused') setRefusedEmail(email);
      }
      return checked;
    }
    setKey('');
    setCode('');
    setAttempt(undefined);
    setCandidate(checked);
    return undefined;
  });
  const sendCode = () => act(async () => {
    const sent = await sendRunPodEmailCode(email.trim());
    if ('problem' in sent) return sent;
    setAttempt(sent.attempt);
    return undefined;
  });
  const connect = (id: string) => act(async () => {
    setCandidate(undefined);
    const { problem } = await connectRunPodAccount(id);
    actions.refresh();
    return problem;
  });
  const disconnect = () => act(async () => {
    const { problem } = await disconnectRunPodAccount();
    actions.refresh();
    return problem;
  });
  const facts = candidate?.account ?? (account.state === 'connected' ? account.account : undefined);
  const problem = account.problem ?? (account.state === 'none' ? 'none' : undefined);
  const signInRefused = refusedEmail !== undefined && refusedEmail === email;
  const methodForm = method === 'api_key'
    ? <form className="space-y-2" onSubmit={(event) => { event.preventDefault(); void check({ method: 'api_key', key: key.trim() }); }}>
      <div className="grid grid-cols-[auto_1fr] items-center gap-x-3">
        <label htmlFor={keyId}><StudioName id="apiKey" /></label>
        <TextField id={keyId} type="password" autoComplete="off" spellCheck={false} value={key} disabled={busy}
          onValueChange={setKey} />
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <Button type="submit" disabled={busy || !key.trim()}><StudioName id="checkAccount" /></Button>
        <a href={runpodKeysPage} target="_blank" rel="noreferrer" className="underline">
          <StudioName id="openRunPodKeys" />
        </a>
      </div>
    </form>
    : attempt
      ? <form className="space-y-2" onSubmit={(event) => {
        event.preventDefault();
        void check({ method: 'email_code', attempt, code: code.trim() });
      }}>
        <div className="grid grid-cols-[auto_1fr] items-center gap-x-3">
          <label htmlFor={codeId}><StudioName id="emailedCode" /></label>
          <TextField id={codeId} inputMode="numeric" autoComplete="one-time-code" maxLength={6} spellCheck={false}
            value={code} disabled={busy} onValueChange={(value) => setCode(value.replace(/\D/g, ''))} />
        </div>
        <div className="flex flex-wrap gap-2">
          <Button type="submit" disabled={busy || code.length !== 6}><StudioName id="checkAccount" /></Button>
          <Button disabled={busy} onClick={() => { setAttempt(undefined); setCode(''); setRefusal(undefined); }}>
            <StudioName id="cancel" />
          </Button>
        </div>
      </form>
      : <form className="space-y-2" onSubmit={(event) => { event.preventDefault(); void sendCode(); }}>
        <div className="grid grid-cols-[auto_1fr] items-center gap-x-3">
          <label htmlFor={emailId}><StudioName id="signInEmail" /></label>
          <TextField id={emailId} type="email" autoComplete="email" spellCheck={false} maxLength={254} value={email}
            disabled={busy} onValueChange={setEmail} />
        </div>
        {signInRefused && <p data-problem="" className="text-shell-status-failure">
          {studioRunPodProblem({ problem: 'sign_in_refused' })}
        </p>}
        <div className="flex flex-wrap gap-2">
          {signInRefused
            ? <Button variant="primary" disabled={busy} onClick={() => { setMethod('api_key'); setRefusal(undefined); }}>
              <StudioName id="useApiKey" />
            </Button>
            : <Button type="submit" disabled={busy || !email.trim()}><StudioName id="sendCode" /></Button>}
        </div>
      </form>;
  return <section aria-labelledby={heading} className="space-y-2 rounded-md border border-shell-divider px-3 py-2 text-sm">
    <header className="flex items-baseline justify-between gap-2">
      <h3 id={heading} className="font-medium"><StudioName id="runpodAccount" /></h3>
      {problem && <span data-problem="" className="text-shell-status-failure">{studioRunPodProblem(problem)}</span>}
    </header>
    {facts && <dl className="grid grid-cols-[auto_1fr] gap-x-3">
      <dt><StudioName id="accountEmail" /></dt><dd>{facts.email ?? '—'}</dd>
      <dt><StudioName id="accountBalance" /></dt><dd>{studioMoney(facts.balance_microusd)}</dd>
    </dl>}
    {candidate ? <div className="flex flex-wrap gap-2">
      <Button variant="primary" disabled={busy} onClick={() => void connect(candidate.candidate)}>
        <StudioName id="connectAccount" />
      </Button>
      <Button disabled={busy} onClick={() => setCandidate(undefined)}><StudioName id="cancel" /></Button>
    </div> : account.state === 'connected' ? adding ? <ActivityAddMachine onDone={() => setAdding(false)} /> : <div className="flex flex-wrap gap-2">
      <Button onClick={() => setAdding(true)}><StudioName id="addMachine" /></Button>
      <Button disabled={busy} onClick={() => void disconnect()}><StudioName id="disconnectAccount" /></Button>
    </div> : <>
      <SegmentedControl
        aria-label={studioName('runpodAccount')}
        value={method}
        onValueChange={(next) => { setMethod(next); setRefusal(undefined); }}
        disabled={busy}
        items={[
          { value: 'email_code', label: studioName('emailCode'), help: 'emailCode' },
          { value: 'api_key', label: studioName('apiKey'), help: 'apiKey' },
        ]}
      />
      {methodForm}
    </>}
    {refusal && <p role="alert">{refusal}</p>}
  </section>;
}

function ActivityCommand({
  name,
  job,
  onClick,
}: {
  name: 'stop' | 'forceStop' | 'resume';
  /** The job the command acts on, which tells apart the commands of each row. */
  job: string;
  onClick: () => void;
}) {
  const command = bindStudioCommand(name, onClick, { keyboard: false, instance: job });
  return (
    <Button {...commandAttributes(command)} disabled={!command.enabled} onClick={command.run}>
      <StudioName id={name} />
    </Button>
  );
}

/**
 * Dismiss All Runs: marks every settled run seen, those the list holds and those still to be read, which takes them
 * off the list; with why its last use failed.
 */
export function useDismissAllRuns() {
  const actions = useStudioJobActions();
  const snapshot = useStudioJobs().data;
  const [failure, setFailure] = useState<string>();
  const settled = !!snapshot && (snapshot.after != null || snapshot.jobs.some((job) => !isLive(job) && !job.seen));
  const command = bindStudioCommand('dismissAllRuns', () => {
    setFailure(undefined);
    void holdWhile(async () => {
      try {
        await actions.dismissAll();
      } catch (error) {
        setFailure(studioRegionIssue('activity', error).reason);
      }
    });
  }, { enabled: settled });
  return { command, failure };
}

/** Reads more of the settled runs not yet seen once the end of the list is shown, while more remain. */
function ActivityMore() {
  const actions = useStudioJobActions();
  const after = useStudioJobs().data?.after;
  const end = useRef<HTMLDivElement>(null);
  const [failure, setFailure] = useState<string>();
  useEffect(() => {
    const node = end.current;
    if (!after || !node) return;
    const shown = new IntersectionObserver((entries) => {
      if (entries.some(({ isIntersecting }) => isIntersecting)) {
        actions.more().then(() => setFailure(undefined), (error: unknown) => setFailure(studioRegionIssue('activity', error).reason));
      }
    });
    shown.observe(node);
    return () => shown.disconnect();
  }, [after, actions]);
  if (!after) return null;
  return <div ref={end} aria-busy={!failure}>
    {failure ? <p role="alert" className="text-xs text-shell-status-failure">{failure}</p> : <RegionSkeleton className="h-10" />}
  </div>;
}

/** Dismiss: marks a settled run seen, which takes it off the list of runs to look at. */
function ActivityDismiss({ job, onClick }: { job: string; onClick: () => void }) {
  const command = bindStudioCommand('dismiss', onClick, { keyboard: false, instance: job });
  return <IconButton size="mark" label={command.label} icon={<X aria-hidden="true" />} {...commandAttributes(command)}
    disabled={!command.enabled} onClick={command.run} />;
}

interface StudioActivityPaneProps {
  projectNames: ReadonlyMap<string, string>;
  onOpenRun: (job: StudioActivityJob) => Promise<boolean>;
  onClose: () => void;
  standalone?: boolean;
  resultState?: ActivityResultState;
  runName?: ActivityRunName;
}

export function StudioActivityPane(props: StudioActivityPaneProps) {
  return (
    <StudioRegionBoundary name="activity">
      <ActivityContent {...props} />
    </StudioRegionBoundary>
  );
}

/**
 * Activity's runs grouped by project, newest first: the window's own project first, then the others
 * in the order of their most recent activity.
 */
export function activityGroups(visible: readonly StudioActivityJob[], ownProject: string | null) {
  const runs = new Map<string, StudioActivityJob[]>();
  for (const job of [...visible].sort((a, b) => activityTime(b) - activityTime(a) || a.job_id.localeCompare(b.job_id))) {
    runs.set(job.project_id, [...(runs.get(job.project_id) ?? []), job]);
  }
  const rank = (projectId: string) => projectId === ownProject ? Infinity : activityTime(runs.get(projectId)![0]);
  return [...runs]
    .sort(([a], [b]) => rank(b) - rank(a))
    .map(([projectId, group]) => ({ projectId, runs: group }));
}

function ActivityProject({ name, children }: PropsWithChildren<{ name: string }>) {
  const heading = useId();
  return (
    <li>
      <section aria-labelledby={heading} className="space-y-2">
        <h3 id={heading} className="truncate text-xs font-medium text-shell-muted">{name}</h3>
        <ul className="space-y-2">{children}</ul>
      </section>
    </li>
  );
}

function ActivityContent({ projectNames, onOpenRun, onClose, standalone, resultState, runName }: StudioActivityPaneProps) {
  useMachinesShown();
  const snapshot = useStudioJobs();
  const unreadable = useStudioUnreadableJobs();
  const actions = useStudioJobActions();
  const [selection, setSelection] = useState<string | null>(null);
  const jobs = snapshot.data?.jobs ?? [];
  const selected = jobs.find((job) => job.job_id === selection);
  const ownProject = useStudioJobsProject();
  const visible = jobs.filter((job) => isLive(job) || !job.seen || job === selected);
  const groups = activityGroups(visible, ownProject);
  const dismissAll = useDismissAllRuns();
  const dismissAllField = (
    <div className="flex flex-wrap items-center justify-end gap-2">
      {dismissAll.failure && <p role="alert" className="text-xs text-shell-status-failure">{dismissAll.failure}</p>}
      <Button {...commandAttributes(dismissAll.command)} disabled={!dismissAll.command.enabled} onClick={dismissAll.command.run}>
        <StudioName id="dismissAllRuns" />
      </Button>
    </div>
  );
  const machine = snapshot.data?.sessions.find((session) => session.id === 'local');
  const remoteMachines = snapshot.data?.sessions.filter((session): session is StudioRemoteSession => 'name' in session) ?? [];
  const machineByJob = new Map(remoteMachines.flatMap((session) => session.job_ids.map((id) => [id, session.name] as const)));
  const spending = snapshot.data?.spending;
  const spendingField = spending && <ActivitySpending spending={spending} />;
  const runpod = snapshot.data?.runpod;
  const runpodField = runpod && <ActivityRunPodAccount account={runpod} />;
  const machineField = machine && (
    <dl className="flex justify-between rounded-md border border-shell-divider px-3 py-2 text-sm">
      <dt className="font-medium"><StudioName id="thisMac" /></dt>
      <dd className="text-shell-muted">{studioMachineStatus(machine.state ?? 'open')}</dd>
    </dl>
  );
  const state: StudioRegionState = snapshot.isError
    ? { kind: 'failed', issue: studioRegionIssue('activity', snapshot.error), retry: actions.refresh }
    : snapshot.isPending
      ? { kind: 'loading' }
      : unreadable.length > 0
        ? {
          kind: 'partial',
          unread: unreadable.map((record) => ({
            key: record.job_id, reason: studioReason('unreadable', record.label ?? record.job_id),
          })),
        }
        : visible.length > 0
          ? { kind: 'result', missing: [] }
          : { kind: 'empty' };

  return (
    <StudioRegion
      state={state}
      skeleton={<RegionSkeleton className="h-20" />}
      empty={(
        <>
          {machineField}
          {runpodField}
          {spendingField}
          {remoteMachines.map((session) => <ActivityMachine key={session.id} machine={session} />)}
          <ul aria-label={studioName('runs')} className="min-h-10 rounded-md border border-dashed border-shell-divider" />
        </>
      )}
    >
      {machineField}
      {runpodField}
      {spendingField}
      {remoteMachines.map((session) => <ActivityMachine key={session.id} machine={session} />)}
      {dismissAllField}
      <ul aria-label={studioName('runs')} className="space-y-3">
        {groups.map(({ projectId, runs }) => (
          <ActivityProject key={projectId} name={projectNames.get(projectId) ?? projectId}>
            {runs.map((job) => (
              <ActivityRun
                key={job.job_id}
                job={job}
                label={runName?.(job) ?? job.label}
                selected={job === selected}
                machine={machineByJob.get(job.job_id)}
                resultState={resultState?.(job)}
                onClose={onClose}
                onOpen={async () => {
                  const opened = await onOpenRun(job);
                  if (!opened) setSelection(job.job_id);
                  return opened;
                }}
              />
            ))}
          </ActivityProject>
        ))}
      </ul>
      <ActivityMore />
      {selected && (standalone
        ? <StudioJobsProvider projectId={selected.project_id}><StudioRunInspector job={selected} /></StudioJobsProvider>
        : <StudioRunInspector job={{ ...selected, label: runName?.(selected) ?? selected.label }} />)}
    </StudioRegion>
  );
}

export function useStudioActivityCount() {
  const snapshot = useStudioJobs();
  return snapshot.data?.jobs.filter(isLive).length ?? 0;
}
