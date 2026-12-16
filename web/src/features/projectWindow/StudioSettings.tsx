import { useQuery, useQueryClient } from '@tanstack/react-query';
import { useId, useLayoutEffect, useRef, useState, useSyncExternalStore, type ReactNode } from 'react';
import { SettingRow, SettingsPage, type SettingsSection } from '@/components/ui/SettingsPage';
import { changeRunMemory, fetchExecutionTargets, fetchRunMemory } from '@/api/jobs';
import { studioFormat, studioName, studioUnit, type StudioNameId } from '@/components/activity/studioVocabulary';
import { StepCard } from '@/components/pipeline/StudioPipelineMap';
import { Checkbox } from '@/components/ui/Checkbox';
import { FieldRow } from '@/components/ui/FieldRow';
import { NumberField } from '@/components/ui/NumberField';
import { SegmentedControl } from '@/components/ui/SegmentedControl';
import { Select } from '@/components/ui/Select';
import { Table, TableCell, TableHeaderCell, TableRow } from '@/components/ui/Table';
import { ValueField } from '@/components/values/ValueField';
import { rawField } from '@/components/values/adapters/raw';
import { defaultLongRunThreshold, defaultPlanAfterUpdate, type JsonValue } from '@/generated/studioContracts';
import type { PlanRunView, PlanStepView } from '@/features/pipeline/planView';
import {
  appearanceChoices, resolveAppearance, setAppearance, subscribeAppearance, type AppearanceChoice, type AppearanceValue,
} from '@/appearance/appearance';
import { durationSetting, readSettings, subscribeSettings, writeSetting } from '@/appearance/appSettings';
import { setHelpShown, useHelpShown } from '@/help/studioHelp';
import { studioShortcuts } from './studioCommands';
import { StudioName, studioLabel } from '@/help/StudioName';

const appearanceRows = {
  theme: { name: 'theme', control: 'segments', values: { system: 'system', light: 'light', dark: 'dark' } },
  face: { name: 'face', control: 'select', values: { system: 'system', 'work-sans': 'faceWorkSans', 'space-grotesk': 'faceSpaceGrotesk' } },
  size: { name: 'textSize', control: 'segments', values: { 12: 'pixels12', 13: 'pixels13', 14: 'pixels14' } },
  density: { name: 'density', control: 'segments', values: { compact: 'compact', regular: 'regular' } },
  card: {
    name: 'card',
    control: 'select',
    values: { flow: 'cardFlowName', 'flow-ui': 'cardFlowUiName', turbo: 'cardTurboName', quiet: 'cardQuietName', ring: 'cardRingName' },
  },
} as const satisfies {
  [Choice in AppearanceChoice]: {
    name: StudioNameId;
    control: 'segments' | 'select';
    values: Record<AppearanceValue<Choice>, StudioNameId>;
  }
};

const subscribe = (notify: () => void) => subscribeAppearance(window, notify);

function useAppearance<Choice extends AppearanceChoice>(choice: Choice) {
  return useSyncExternalStore(subscribe, () => resolveAppearance(choice, window));
}

function AppearanceRow<Choice extends AppearanceChoice>({ choice }: { choice: Choice }) {
  const value = useAppearance(choice);
  const row = appearanceRows[choice];
  const items = Object.entries(row.values).map(([value, name]) => ({
    value: value as AppearanceValue<Choice>, ...studioLabel(name as StudioNameId),
    // A card look's own name has no help; the command that chooses it does.
    ...choice === 'card' && { help: appearanceChoices.card.commands[value as AppearanceValue<'card'>] },
  }));
  const change = (next: AppearanceValue<Choice>) => setAppearance(window, choice, next);
  const label = studioName(row.name);
  return (
    <SettingRow label={label} help={row.name} search={items.map(({ label }) => label).join(' ')}>
      {row.control === 'select'
        ? <Select aria-label={studioName(row.name)} items={items} value={value} onValueChange={change} />
        : <SegmentedControl aria-label={studioName(row.name)} items={items} value={value} onValueChange={change} />}
    </SettingRow>
  );
}

const seeds = { id: 'seed', label: 'Seed', values: [{ id: '0', label: 'Seed 0', valueLabel: '0' }, { id: '1', label: 'Seed 1', valueLabel: '1' }] };
const rates = { id: 'rate', label: 'Rate', values: [{ id: 'low', label: 'Rate 0.001', valueLabel: '0.001' }, { id: 'high', label: 'Rate 0.01', valueLabel: '0.01' }] };
const sampleStates = ['succeeded', 'succeeded', 'running', 'not_run'] as const;
const sampleStep: PlanStepView = {
  id: 'reach', label: 'reach', kind: 'train', sweeps: [rates, seeds], inputs: [],
  runs: rates.values.flatMap((rate, r) => seeds.values.map((seed, s): PlanRunView => {
    const state = sampleStates[r * 2 + s];
    return { id: `${rate.id}-${seed.id}`, label: `${rate.label} · ${seed.label}`, values: { rate: rate.id, seed: seed.id }, status: state, state, results: [], onRun: 'submit' };
  })),
  statusCounts: { succeeded: 2, running: 1, not_run: 1 },
};
const sampleRuns = [['run-1', 0, 0.412], ['run-2', 1, 0.388]] as const;
const none = () => {};

/** The real components, drawn with fixed values, so an appearance change is seen as it is made. */
function Specimen() {
  const id = useId();
  const group = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => { group.current!.inert = true; }, []);
  return (
    <div ref={group} role="group" aria-label={studioName('specimen')} data-settings-specimen className="grid content-start gap-3">
      <StepCard step={sampleStep} selection={null} presentation={{}} applySelection={none} chooseStep={none}
        compact={false} dimmed={false} />
      <div className="grid gap-1">
        <ValueField model={rawField({
          id: `${id}-rate`, ...studioLabel('learningRate'), type: { kind: 'number' }, value: 0.003, change: none,
        })} />
        <FieldRow {...studioLabel('seed')}>
          <SegmentedControl aria-label={studioName('seed')} value="0" onValueChange={none}
            items={seeds.values.map(({ id, label }) => ({ value: id, label }))} />
        </FieldRow>
      </div>
      <Table aria-label={studioName('runs')} columns={[{ least: '4rem' }, { least: '3rem' }, { least: '4rem' }]}
        box={{ className: 'rounded-control border border-shell-divider' }}>
        <thead><tr>
          <TableHeaderCell scope="col"><StudioName id="runColumn" /></TableHeaderCell>
          <TableHeaderCell scope="col"><StudioName id="seed" /></TableHeaderCell>
          <TableHeaderCell scope="col"><StudioName id="learningRate" /></TableHeaderCell>
        </tr></thead>
        <tbody>{sampleRuns.map(([run, seed, value], index) => (
          <TableRow key={run} selected={index === 0}>
            <TableCell>{run}</TableCell>
            <TableCell className="tabular-nums">{seed}</TableCell>
            <TableCell className="tabular-nums">{value}</TableCell>
          </TableRow>
        ))}</tbody>
      </Table>
    </div>
  );
}

function HelpRow() {
  const shown = useHelpShown();
  return (
    <SettingRow {...studioLabel('help')}>
      <Checkbox aria-label={studioName('help')} checked={shown} onCheckedChange={setHelpShown} />
    </SettingRow>
  );
}

/** An app setting that is a duration, stored under its name as a number of `unit`. */
function DurationRow({ setting, unit, fallback }: {
  setting: 'longRunThreshold' | 'planAfterUpdate'; unit: 'second' | 'day'; fallback: number;
}) {
  const stored = useSyncExternalStore((notify) => subscribeSettings(window, notify), () => durationSetting(readSettings(window)[setting], fallback));
  const [draft, setDraft] = useState<number | null>();
  return (
    <SettingRow {...studioLabel(setting)}>
      <NumberField aria-label={studioName(setting)} className="w-20" min={0} step={1} value={draft === undefined ? stored : draft}
        onValueChange={setDraft}
        onValueCommitted={(next) => { setDraft(undefined); if (next !== null) void writeSetting(window, setting, next); }} />
      <span className="text-shell-muted">{studioUnit(unit)}</span>
    </SettingRow>
  );
}

const GIB = 2 ** 30;
const gibibytes = (bytes: number) => Math.round(bytes / GIB * 10) / 10;

/** The memory runs on This Mac may use together, in GiB, beside the machine's memory. */
function RunMemoryRow() {
  const queries = useQueryClient();
  const memory = useQuery({ queryKey: ['run-memory'], queryFn: ({ signal }) => fetchRunMemory(signal) });
  const [draft, setDraft] = useState<number | null>();
  const shown = memory.data && gibibytes(memory.data.limit);
  const commit = async (next: number | null) => {
    setDraft(undefined);
    if (next === null || !memory.data || next === shown) return;
    const limit = next === gibibytes(memory.data.default) ? null : Math.round(next * GIB);
    queries.setQueryData(['run-memory'], await changeRunMemory(limit));
  };
  return (
    <SettingRow {...studioLabel('memoryForRuns')}>
      <NumberField aria-label={studioName('memoryForRuns')} className="w-20" min={0.1} step={1}
        value={draft === undefined ? shown ?? null : draft} disabled={!memory.data}
        onValueChange={setDraft} onValueCommitted={(next) => void commit(next)} />
      <span className="text-shell-muted">{studioUnit('gibibyte')}</span>
      {memory.data && <span data-machine-memory className="text-shell-muted">
        {studioFormat('ofTotal', { total: `${gibibytes(memory.data.total)} ${studioUnit('gibibyte')}` })}
      </span>}
    </SettingRow>
  );
}

/** Each machine a run can be started on, with the devices it reports. */
function Machines() {
  const targets = useQuery({ queryKey: ['execution-targets', []], queryFn: ({ signal }) => fetchExecutionTargets([], signal) });
  return targets.data?.targets.map(({ profile }) => {
    const devices = profile.kind === 'local'
      ? profile.runtime?.devices.join(' · ') ?? ''
      : Object.entries(profile.resources).map(([name, value]) => `${name} ${typeof value === 'object' ? JSON.stringify(value) : String(value)}`).join(' · ');
    return (
      <SettingRow key={profile.id} label={profile.label} search={devices}>
        {devices && <span className="text-shell-muted">{devices}</span>}
      </SettingRow>
    );
  });
}

/** Studio's Settings: the app's settings, then the open project's (`project`) when there is one. */
export function StudioSettings({ project }: { project?: ReactNode }) {
  const sections: SettingsSection[] = [
    {
      id: 'appearance', title: studioName('appearance'), help: 'appearance', rows: (
        <div className="studio-settings-appearance">
          <div className="shell-settings__rows">
            {(Object.keys(appearanceRows) as AppearanceChoice[]).map((choice) => <AppearanceRow key={choice} choice={choice} />)}
            <HelpRow />
          </div>
          <Specimen />
        </div>
      ),
    },
    { id: 'runs', title: studioName('runs'), help: 'runs', rows: <div className="shell-settings__rows">
      <DurationRow setting="longRunThreshold" unit="second" fallback={defaultLongRunThreshold} />
      <RunMemoryRow />
      <DurationRow setting="planAfterUpdate" unit="day" fallback={defaultPlanAfterUpdate} />
    </div> },
    {
      id: 'shortcuts', title: studioName('shortcuts'), help: 'shortcuts', rows: (
        <div className="shell-settings__rows">
          {studioShortcuts().map(({ label, help, keys }) => (
            <SettingRow key={`${label} ${keys}`} label={label} help={help}><kbd className="font-sans text-shell-muted">{keys}</kbd></SettingRow>
          ))}
        </div>
      ),
    },
    { id: 'machines', title: studioName('machines'), help: 'machines', rows: <div className="shell-settings__rows"><Machines /></div> },
    ...project ? [{ id: 'project', title: studioName('thisProject'), help: 'thisProject' as const, rows: <div className="shell-settings__rows">{project}</div> }] : [],
  ];
  return <SettingsPage label={studioName('settings')} searchLabel={studioName('searchSettings')} sections={sections} />;
}

/** A project setting counted in days. The default is never written: a value equal to it removes the stored setting. */
function DaysRow({ setting, name, defaultDays, stored, change }: {
  setting: 'keep_superseded' | 'keep_removed';
  name: 'keepSuperseded' | 'keepRemoved';
  defaultDays: number | null | undefined;
  stored: unknown;
  change: ProjectSettingChange;
}) {
  const [draft, setDraft] = useState<number | null>();
  const days = stored === 'none' || stored === null ? 0 : typeof stored === 'number' ? stored : defaultDays ?? null;
  const label = studioName(name);
  return (
    <SettingRow {...studioLabel(name)}>
      <NumberField aria-label={studioName(name)} className="w-20" min={0} step={1} value={draft === undefined ? days : draft}
        onValueChange={setDraft}
        onValueCommitted={(next) => {
          setDraft(undefined);
          if (next === null || next === days) return;
          change(label, setting, next === defaultDays ? undefined : next);
        }} />
      <span className="text-shell-muted">{studioUnit('day')}</span>
    </SettingRow>
  );
}

type ProjectSettingChange = (name: string, setting: 'keep_superseded' | 'keep_removed' | 'run_only_on_request', value: JsonValue | undefined) => void;

/** The open project's settings, which are written to the project. */
export function ProjectSettingRows({ settings, defaultDays, defaultRemovedDays, steps, change }: {
  settings: Readonly<Record<string, unknown>>;
  /** The days superseded runs are kept while the project names none. */
  defaultDays: number | null | undefined;
  /** The days removed results are kept in the trash while the project names none. */
  defaultRemovedDays: number | null | undefined;
  steps: readonly { id: string; label: string }[];
  change: ProjectSettingChange;
}) {
  const held = new Set(Array.isArray(settings.run_only_on_request) ? settings.run_only_on_request as string[] : []);
  const holdLabel = studioName('manualSteps');
  return (
    <>
      <DaysRow setting="keep_superseded" name="keepSuperseded" defaultDays={defaultDays} stored={settings.keep_superseded} change={change} />
      <DaysRow setting="keep_removed" name="keepRemoved" defaultDays={defaultRemovedDays} stored={settings.keep_removed} change={change} />
      {steps.length > 0 && <SettingRow {...studioLabel('manualSteps')} search={steps.map(({ label }) => label).join(' ')}>
        <div role="group" aria-label={studioName('manualSteps')} className="grid gap-1">
          {steps.map(({ id, label }) => (
            <Checkbox key={id} label={label} checked={held.has(id)} onCheckedChange={(checked) => {
              const next = checked ? [...held, id] : [...held].filter((step) => step !== id);
              change(holdLabel, 'run_only_on_request', steps.map((step) => step.id).filter((step) => next.includes(step)));
            }} />
          ))}
        </div>
      </SettingRow>}
    </>
  );
}
