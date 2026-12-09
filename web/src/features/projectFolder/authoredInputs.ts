import { StepReferenceSchema, type InputBinding, type Project, type StepReference } from '@/generated/studioContracts';
import { baseStep } from './baseDescendants';

/** The step selections an input binds: one reference is a list of one; a binding of anything else has none. */
export function stepSelections(binding: InputBinding | null | undefined): StepReference[] | undefined {
  if (Array.isArray(binding)) return binding;
  const reference = StepReferenceSchema.safeParse(binding);
  return reference.success ? [reference.data] : undefined;
}

/** What each input of step `id` binds. One the step leaves out is its base step's, and one it sets to null has none. */
export function stepBindings(steps: NonNullable<Project['steps']>, id: string) {
  const chain: string[] = [];
  for (let at: string | undefined = id; at !== undefined && steps[at] && !chain.includes(at); at = baseStep(steps[at])) chain.push(at);
  const bindings = new Map<string, InputBinding>();
  for (const at of chain.reverse()) {
    for (const [role, binding] of Object.entries(steps[at].inputs ?? {})) {
      if (binding === null) bindings.delete(role);
      else bindings.set(role, binding);
    }
  }
  return bindings;
}

/** A step selection by the ID the plan gives its input: its role, or its role and place in the role's list. */
export interface AuthoredSelection {
  readonly id: string;
  readonly reference: StepReference;
}

/** The selections of other steps that step `id` reads, as its file and its base steps' files write them. */
export function authoredSelections({ steps }: Pick<Project, 'steps'>, id: string): AuthoredSelection[] {
  return [...stepBindings(steps ?? {}, id)].flatMap(([role, binding]) => (stepSelections(binding) ?? [])
    .map((reference, index) => ({ id: Array.isArray(binding) ? `${role}.${index}` : role, reference })));
}
