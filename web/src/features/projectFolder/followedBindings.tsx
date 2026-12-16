import { useQueries } from '@tanstack/react-query';
import { stepName } from '@/components/pipeline/mapGroups';
import { fetchRunFollowed } from '@/api/jobs';
import { studioFieldLabel, studioFormat } from '@/components/activity/studioVocabulary';
import { UnreadStatus } from '@/components/ui/StatusMark';
import { humanizeLabel } from '@/components/values/humanizeLabel';
import { isRecord } from '@/components/values/adapters/raw';
import type { PlanRunView, PlanStepView } from '@/features/pipeline/planView';
import {
  FollowedReferenceSchema, FollowedValueSchema, type FollowedReference, type FollowedValue, type InputBinding, type JsonValue,
  type Project, type Step, type StudioRunFollowed, type StudioRunFollowedMember,
} from '@/generated/studioContracts';
import { stepBindings, stepSelections } from './authoredInputs';
import { documentPayload } from './documentPayload';
import { savedRunKey } from './projectWindowPlan';
import { savedRunId } from './planShares';

type Bindings = Readonly<Record<string, InputBinding | null | undefined>>;

export function followedReference(binding: unknown): FollowedReference | undefined {
  const read = FollowedReferenceSchema.safeParse(binding);
  return read.success ? read.data : undefined;
}

export function followedValue(value: unknown): FollowedValue | undefined {
  const read = FollowedValueSchema.safeParse(value);
  return read.success ? read.data : undefined;
}

/** The steps whose runs role `role` binds: those it selects, or, where it follows a role for its definition, that role's. */
export function roleSources(bindings: Bindings, role: string, seen: readonly string[] = []): string[] {
  if (seen.includes(role)) return [];
  const binding = bindings[role];
  const selections = stepSelections(binding);
  if (selections) return [...new Set(selections.flatMap(({ step, element }) => element == null ? [step] : []))];
  const follow = followedReference(binding);
  return follow && follow.input == null ? roleSources(bindings, follow.of, [...seen, role]) : [];
}

/** The roles step `id` binds: in its file and its bases', in its sweep's patches, and by following. */
function boundRoles(project: Pick<Project, 'steps'>, plan: readonly PlanStepView[], id: string) {
  const planned = plan.find((step) => step.id === id);
  return new Set([
    ...stepBindings(project.steps ?? {}, id).keys(),
    ...[...planned?.inputs ?? [], ...planned?.followed ?? []].map((input) => input.id.split(/[.:]/)[0]),
  ]);
}

/**
 * What input `input` of a step can read from another role's run: for a role read for its definition, the run each
 * member of a role bound to steps came from; for another, the `input` each role's runs used, where those runs bind one.
 */
export function inputFollows({ input, definition, roles, bindings, project, plan }: {
  input: string;
  definition: boolean;
  /** The step's other roles, each with whether it reads steps' runs only for their definition. */
  roles: readonly { readonly name: string; readonly definition: boolean }[];
  bindings: Bindings;
  project: Pick<Project, 'steps'>;
  plan: readonly PlanStepView[];
}): { binding: FollowedReference; label: string }[] {
  const others = roles.filter(({ name }) => name !== input);
  if (definition) {
    return others.filter(({ name, definition: read }) => !read && stepSelections(bindings[name])?.length).map(({ name }) => ({
      binding: { of: name }, label: studioFormat('followDefinition', { role: humanizeLabel(name) }),
    }));
  }
  return others.filter(({ name }) => {
    const sources = roleSources(bindings, name);
    return sources.length > 0 && sources.every((source) => boundRoles(project, plan, source).has(input));
  }).map(({ name }) => ({
    binding: { of: name, input },
    label: studioFormat('followInput', { input: humanizeLabel(input), role: humanizeLabel(name) }),
  }));
}

/** A JSON schema's object properties, with `$ref`s into its root's `$defs` resolved. */
function properties(schema: JsonValue | undefined, root: JsonValue): Record<string, JsonValue> | undefined {
  const resolved = (node: JsonValue | undefined): JsonValue | undefined => {
    if (!isRecord(node)) return node;
    const ref = node.$ref;
    if (typeof ref === 'string' && ref.startsWith('#/$defs/') && isRecord(root) && isRecord(root.$defs)) {
      return resolved(root.$defs[ref.slice('#/$defs/'.length)]);
    }
    const [only] = Array.isArray(node.allOf) && node.allOf.length === 1 ? node.allOf : [];
    return only === undefined ? node : resolved(only);
  };
  const node = resolved(schema);
  return isRecord(node) && isRecord(node.properties)
    ? Object.fromEntries(Object.entries(node.properties).map(([name, value]) => [name, resolved(value) ?? null])) : undefined;
}

/** The leaf settings a schema declares, each by its dotted path under `prefix`. */
function schemaLeaves(schema: JsonValue, root: JsonValue, prefix: readonly string[]): string[][] {
  const named = properties(schema, root);
  if (!named) return prefix.length ? [[...prefix]] : [];
  return Object.entries(named).flatMap(([name, value]) => schemaLeaves(value, root, [...prefix, name]));
}

/** The method a Train step trains by, as its own or its base step's definition states it. */
function trainMethod(project: Pick<Project, 'steps' | 'documents'>, composed: Readonly<Record<string, JsonValue>> | undefined, id: string) {
  for (let at: string | undefined = id, seen = 0; at && seen < 16; seen += 1) {
    const step: Step | null | undefined = project.steps?.[at];
    if (!step || step.kind !== 'train') return undefined;
    if ('inline' in step.base) {
      const method = step.base.inline.method;
      if (typeof method === 'string') return method;
      const document = isRecord(method) && typeof method.document === 'string' ? method.document : undefined;
      const payload = document ? documentPayload(project.documents, composed, document) : undefined;
      return isRecord(payload) && typeof payload.method === 'string' ? payload.method : undefined;
    }
    at = 'step' in step.base ? step.base.step : undefined;
  }
  return undefined;
}

export interface RoleSettings {
  readonly role: string;
  /** Each setting the role's runs have, by its dotted path in the run's definition. */
  readonly settings: readonly { readonly path: string; readonly label: string }[];
}

/**
 * The settings the runs of each of `roles` have, which a parameter can read from them: the settings their Train method
 * declares, where every step the role binds trains by the same method.
 */
export function roleSettings({ roles, bindings, project, composed, methods }: {
  roles: readonly string[];
  bindings: Bindings;
  project: Pick<Project, 'steps' | 'documents'>;
  composed?: Readonly<Record<string, JsonValue>>;
  /** Each Train method's settings schema, by its key. */
  methods: ReadonlyMap<string, JsonValue>;
}): RoleSettings[] {
  return roles.flatMap((role) => {
    const keys = new Set(roleSources(bindings, role).map((source) => trainMethod(project, composed, source)));
    const [key] = keys;
    const schema = keys.size === 1 && key ? methods.get(key) : undefined;
    if (!schema) return [];
    const settings = schemaLeaves(schema, schema, []).map((path) => ({
      path: ['settings', ...path].join('.'), label: path.map(humanizeLabel).join(' · '),
    }));
    return settings.length ? [{ role, settings }] : [];
  });
}

/** A producer member as the window names it: its step, and its run where the step has several. */
export function memberText(members: readonly StudioRunFollowedMember[] | undefined, steps: readonly PlanStepView[]) {
  return members?.map(({ run }) => {
    const step = steps.find(({ id }) => id === run.step);
    if (!step) return run.step;
    const shown = step.runs.length > 1 ? step.runs.find(({ id }) => id === savedRunId(run)) : undefined;
    return shown ? studioFormat('stepRun', { step: stepName(step), run: shown.label }) : stepName(step);
  }).join(', ');
}

export function valueText(value: JsonValue | undefined) {
  return value === undefined ? undefined : typeof value === 'string' ? value : JSON.stringify(value);
}

/**
 * What each of `runs` receives at a followed input or value, read for each run as the list is drawn: the run's name,
 * then `text` of what it follows.
 */
export function FollowedRows({ project, revision, runs, label, text }: {
  project: string;
  revision: string;
  runs: readonly PlanRunView[];
  /** The field's name, which names the list. */
  label: string;
  text: (read: StudioRunFollowed) => string | undefined;
}) {
  const reads = useQueries({
    queries: runs.map(({ id }) => {
      const { variant, step, row } = savedRunKey(id);
      return {
        queryKey: ['run-followed', project, revision, variant, step, row],
        queryFn: ({ signal }: { signal: AbortSignal }) => fetchRunFollowed(project, revision, variant, step, row, signal),
        staleTime: Infinity,
      };
    }),
  });
  return <ul aria-label={studioFieldLabel('runs', label)} className="grid gap-0.5 px-control-inline text-shell-muted">
    {runs.map((run, index) => {
      const read = reads[index];
      const shown = read.data && text(read.data);
      return <li key={run.id} className="flex min-w-0 items-center gap-1">
        <span className="truncate">{run.label}</span>
        <span aria-hidden="true">·</span>
        {read.data ? <span className="truncate text-shell-foreground">{shown ?? '—'}</span>
          : read.isError ? <span>—</span> : <UnreadStatus className="h-3 w-10" />}
      </li>;
    })}
  </ul>;
}
