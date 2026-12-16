import type { StudioNameId, StudioResultState, StudioRunStatusId } from "@/components/activity/studioVocabulary";
import type { RegionPending } from "@/components/activity/StudioRegion";
import type { SeenRun } from "@/components/ui/StatusMark";
import type {
  ReceiptValidity, RunAction, StepKind, StudioActivityJob, StudioDefinitionChange, StudioPlanFollowedInput, Refusal, StudioSavedTrainChange, StudioSetUse, VersionNotice,
} from "@/generated/studioContracts";

export interface RunAddress {
  readonly stepId: string;
  readonly runId: string;
}

export interface PlanRunEdge {
  readonly from: RunAddress;
  readonly to: RunAddress;
  /** The reader's input is already held by the producer's request, so Run does not bring the producer up to date. */
  readonly settled?: true;
}

export interface PlanSweepValueView {
  readonly id: string;
  /** The value's full name, which names its axis. */
  readonly label: string;
  /** The value's name where its axis is already named, as under a sweep's title. */
  readonly valueLabel: string;
}

export interface PlanSweepView {
  readonly id: string;
  readonly label: string;
  readonly values: readonly PlanSweepValueView[];
  /** What the axis varies when it is not a sweep: a Set the step uses across runs, or copies of a run. */
  readonly reads?: { readonly kind: 'set'; readonly set: string } | { readonly kind: 'copies' };
}

/** The result of a run whose validity the backend reports. */
export interface PlanResultView {
  readonly requestId: string;
  readonly jobId: string;
  readonly validity: ReceiptValidity;
  /** What differs between the code and environment that made it and the present ones, once a shown run's detail is read. */
  readonly notice?: VersionNotice;
}

export interface PlanRunView {
  readonly id: string;
  readonly label: string;
  readonly values: Readonly<Record<string, string>>;
  /** Absent, with `state` and `onRun`, while the run's results are unread. */
  readonly status?: StudioRunStatusId;
  /** The status with the results' validity folded in; what the run's mark draws. */
  readonly state?: StudioResultState;
  /** What the run was last seen with, which only its mark draws while `state` is unread. */
  readonly seen?: SeenRun;
  readonly results: readonly PlanResultView[];
  /** The problems that keep the run from running; each names its place. */
  readonly problems?: readonly Refusal[];
  /** The definition change that left the run's result out of date. */
  readonly change?: StudioDefinitionChange | StudioSavedTrainChange;
  /** The run of another step this run reads, which cannot run, and so keeps this one from running. */
  readonly blockedBy?: { readonly stepId: string; readonly label: string };
  /** What the run's attempts report, which names nothing in the definition. */
  readonly reason?: string;
  readonly openingReason?: string;
  readonly openingErrors?: readonly string[];
  /** Whether the run failed because its machine opening did, which Dismiss ends. */
  readonly failedOpening?: boolean;
  /** The phase the run's live attempt is in. */
  readonly phase?: string;
  readonly progress?: NonNullable<StudioActivityJob["progress"]>;
  /** When the run's live attempt entered its running phase, in milliseconds since the epoch. */
  readonly runningSinceMs?: number;
  readonly collectionProgress?: NonNullable<StudioActivityJob["collection_progress"]>;
  /** What an Evaluate run's result records. */
  readonly record?: PlanEvaluationRecord;
  /** The bytes an Evaluate run's result will store, as Plan expects them. */
  readonly keptBytes?: number;
  readonly variant?: string;
  /** What Run does with the run: start it, join its live attempt, keep its result, or nothing, as it cannot run. */
  readonly onRun?: RunAction;
  /** The rented machine the run's live attempt is on. */
  readonly liveTarget?: string;
}

/** What an Evaluate result records of the attempt that made it. */
export interface PlanEvaluationRecord {
  readonly trials?: number;
  readonly replicates?: number;
  /** When the attempt started and ended, in milliseconds since the epoch. */
  readonly span?: { readonly startMs: number; readonly endMs: number };
  readonly sizeBytes: number;
}

export interface PlanInputView {
  readonly id: string;
  readonly sourceStepId?: string;
  /** The name of the step it reads. */
  readonly sourceLabel?: string;
  /** It reads the source step's runs only for what they state: its edge is not a product edge, and is never waited on. */
  readonly definition?: boolean;
  readonly subset?: {
    readonly terms: readonly string[];
    /** How many of the producer's runs it chooses; absent until the plan, or the results that decide it, are read. */
    readonly count?: { readonly chosen: number; readonly total: number };
    /** Whether the members are a lowest or highest term's ranks. */
    readonly ranked?: boolean;
    readonly memberGroups?: readonly {
      label?: string;
      members: readonly { id: string; label: string }[];
    }[];
  };
}

export interface PlanStepView {
  /** The step's key. */
  readonly id: string;
  /** The step's name, as the project snapshot names it. */
  readonly label: string;
  readonly kind: StepKind;
  /** The one fact a card draws under its name, such as the method a Synthesize step determines its model by. */
  readonly detail?: { readonly name: StudioNameId; readonly value: string };
  /** The path of the group the step is shown in, outermost first; empty or absent for none. */
  readonly group?: readonly string[];
  readonly sweeps: readonly PlanSweepView[];
  readonly runs: readonly PlanRunView[];
  readonly inputs: readonly PlanInputView[];
  /** The roles bound by following another role, which read no source step of their own. */
  readonly followed?: readonly StudioPlanFollowedInput[];
  readonly documentIds?: Readonly<Record<string, string>>;
  readonly documentUses?: readonly string[];
  /** The Sets the step uses, as the Service reads them: across runs first, then in trials, those of some runs last. */
  readonly setUses?: readonly StudioSetUse[];
  /** How many of the runs that count are in each state; absent while any run's results are unread. */
  readonly statusCounts?: Readonly<Partial<Record<StudioResultState, number>>>;
  /** How a run rule reading the step writes each of its axes' values, by axis and value id. */
  readonly ruleAxes?: Readonly<Record<string, Readonly<Record<string, string>>>>;
  /** Whether the step has an optional axis: runs beside its own, which a step based on it takes only when it asks. */
  readonly optionalRuns?: true;
  /**
   * The refusal of the last gesture on the step, which makes it Can't run: with its `reason` when its mark carries the
   * text, without when the step's Problems state it.
   */
  readonly refusal?: { readonly reason?: string };
  /** A step being added: drawn from the gesture until the plan that has it is read, and taking no gestures. */
  readonly adding?: boolean;
  /** A step of the shown revision not compiled yet, drawn from an `earlier` revision or from its `first` drawing. */
  readonly pending?: RegionPending;
}

// Presentation input for the regions. IDs, values, status and edges are supplied
// by the plan reader. These types do not describe an HTTP response.
export interface PlanView {
  /** In dependency order: each step after the steps it reads. */
  readonly steps: readonly PlanStepView[];
  readonly edges: readonly PlanRunEdge[];
}

/** An output's name: its card (when another card's), its operation's name, and its product. */
export function outputName(...parts: readonly string[]) {
  return parts.join(' · ');
}

/** What every one of `runs` was last seen with, while all are unread; none when they differ. */
export function sharedSeen(runs: readonly PlanRunView[]): SeenRun | undefined {
  const seen = runs[0]?.seen;
  return seen && runs.every((run) => run.seen?.status === seen.status) ? seen : undefined;
}

const settled = new Set<StudioRunStatusId>(["succeeded", "stale"]);

export function runResultState(status: StudioRunStatusId, results: readonly PlanResultView[]): StudioResultState {
  if (!settled.has(status) || !results.length) return status;
  return results.some(({ validity }) => validity.state === "stale") ? "stale" : status;
}
