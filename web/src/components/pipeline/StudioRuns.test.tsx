// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { useState, type ComponentProps } from "react";
import { afterEach, expect, it, vi } from "vitest";
import type { ContentObjectRef } from "@/generated/studioContracts";
import type { PlanStepView, PlanView } from "@/features/pipeline/planView";
import { emptyPipelineSelection, selectStep, type PipelineSelection, type PipelineSelectionState } from "@/features/pipeline/selection";
import { bindStudioCommand } from "@/features/projectWindow/studioCommands";
import { WindowSelection } from "@/features/pipeline/selectedRuns";
import { studioBytes, studioDateTime, studioDuration, studioRunPhase } from "@/components/activity/studioVocabulary";
import { StudioRunControls, StudioRuns, StudioStepInspector } from "./StudioRuns";
import { studioName, studioRunStatus } from '@/components/activity/studioVocabulary';

const train: PlanStepView = {
  id: "train",
  kind: "train",
  label: "Train arm",
  inputs: [],
  sweeps: [
    { id: "rate", label: "Rate", values: [{ id: "low", label: "Rate 0.001", valueLabel: "0.001" }, { id: "high", label: "Rate 0.003", valueLabel: "0.003" }] },
    { id: "seed", label: "Seed", values: [{ id: "one", label: "Seed 1", valueLabel: "1" }, { id: "two", label: "Seed 2", valueLabel: "2" }] },
  ],
  runs: [
    { id: "a", label: "Rate 0.001 · Seed 1", values: { rate: "low", seed: "one" }, status: "succeeded", state: "succeeded", results: [], onRun: 'submit' },
    { id: "b", label: "Rate 0.003 · Seed 1", values: { rate: "high", seed: "one" }, status: "succeeded", state: "succeeded", results: [], onRun: 'submit' },
    { id: "c", label: "Rate 0.003 · Seed 2", values: { rate: "high", seed: "two" }, status: "stale", state: "stale", results: [], onRun: 'submit', reason: "Learning rate 0.001 → 0.003" },
  ],
  statusCounts: { succeeded: 2, stale: 1 },
};
const evaluate: PlanStepView = {
  id: "eval", kind: "evaluate", label: "Test reach", inputs: [], sweeps: [], statusCounts: { not_run: 1 },
  runs: [{ id: "a", label: "Straight reach", values: {}, status: "not_run", state: "not_run", results: [], onRun: 'submit' }],
};
const plan: PlanView = {
  steps: [train, evaluate],
  edges: [{ from: { stepId: train.id, runId: "b" }, to: { stepId: evaluate.id, runId: "a" } }],
};
const result = { kind: "result", missing: [] } as const;

/** The step inspector in a window whose selection is its state's. */
function Inspector(props: ComponentProps<typeof StudioStepInspector>) {
  return <WindowSelection selection={props.state.selection}><StudioStepInspector {...props} /></WindowSelection>;
}

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

function showRuns(step: PlanStepView, run?: (selection: PipelineSelection | null) => void) {
  vi.spyOn(Element.prototype, "clientHeight", "get").mockReturnValue(360);
  vi.spyOn(HTMLElement.prototype, "offsetHeight", "get").mockReturnValue(44);
  function TestRuns() {
    const [state, setState] = useState<PipelineSelectionState>(() => selectStep(emptyPipelineSelection, step.id));
    const [pivot, setPivot] = useState(false);
    const selection = { step, state, onSelectionChange: setState };
    return <WindowSelection selection={state.selection}>
      <StudioRunControls commands={run ? [bindStudioCommand("run", () => run(state.selection))] : undefined}
        pivotCommand={step.sweeps.length > 1 ? bindStudioCommand("pivot", () => setPivot(!pivot)) : undefined}
        pivotActive={pivot} />
      <StudioRuns plan={plan} region={result} pivotActive={pivot} {...selection} />
      <StudioStepInspector plan={plan} {...selection} onChooseStep={(stepId) => setState(selectStep(state, stepId))} />
    </WindowSelection>;
  }
  return render(<TestRuns />);
}

it("identifies runs by ordinal and the fields that differ, and runs the selected rows", () => {
  const perform = vi.fn();
  showRuns(train, perform);
  const table = screen.getByRole("table", { name: studioName('runs') });
  expect(within(table).getAllByRole("columnheader").map(({ textContent }) => textContent)).toEqual(["Rate", "Seed", "Status", "Progress"]);
  expect(within(table).getAllByRole("rowheader").map((header) => header.querySelector("[data-run-ordinal]")?.textContent))
    .toEqual(["1", "2", "3"]);
  expect(within(table).queryByRole("cell", { name: "B" })).toBeNull();
  expect(screen.queryByRole("group", { name: "Rate" })).toBeNull();

  fireEvent.click(within(table).getByRole("button", { name: /^\d+ Rate 0.003 · Seed 1$/ }));
  fireEvent.click(within(table).getByRole("button", { name: /^\d+ Rate 0.003 · Seed 2$/ }), { metaKey: true });
  expect(within(table).getByRole("button", { name: /^\d+ Rate 0.003 · Seed 2$/ }).getAttribute("aria-current")).toBe("true");
  fireEvent.click(screen.getByRole("button", { name: studioName('run') }));
  expect(perform).toHaveBeenLastCalledWith({ kind: "rows", stepId: "train", runIds: ["b", "c"] });
  expect(within(table).queryByText("Learning rate 0.001 → 0.003")).toBeNull();
  expect(screen.getByText("Learning rate 0.001 → 0.003")).toBeDefined();
  expect(screen.getByRole("button", { name: "Select Used By Test reach 1 of 1" })).toBeDefined();
});

it("puts the opening stage in the status tooltip and keeps provider error lines in the inspector", () => {
  const summary = "Acquiring: RunPod HTTP 400: Placement refused";
  const line = "The GPU had no slots with this CUDA version.";
  showRuns({
    ...train,
    runs: [
      { ...train.runs[0], status: "starting", openingReason: "Opening machine: connecting" },
      { ...train.runs[1], status: "failed", openingReason: summary, reason: summary, openingErrors: [line] },
    ],
    statusCounts: { starting: 1, failed: 1 },
  });
  const table = within(screen.getByRole("table", { name: studioName('runs') }));
  expect(table.queryByText("Opening machine: connecting")).toBeNull();
  expect(table.getAllByRole("cell").filter((cell) => cell.getAttribute("aria-description")).map((cell) => cell.querySelector<HTMLElement>("[data-app-tip]")?.dataset.appTip))
    .toEqual(["Opening machine: connecting", summary]);
  expect(table.queryByText(line)).toBeNull();
  fireEvent.click(table.getByRole("button", { name: /^\d+ Rate 0.003 · Seed 1$/ }));
  expect(screen.getByText(line)).toBeDefined();
});

it("virtualizes an authoritative 1,000-row result and keeps its full accessible count", () => {
  const runs = Array.from({ length: 1000 }, (_, index) => ({ ...train.runs[0], id: String(index), label: `Reach ${index}` }));
  showRuns({ ...train, runs, statusCounts: { succeeded: runs.length } });
  const table = screen.getByRole("table", { name: studioName('runs') });
  expect(table.getAttribute("aria-rowcount")).toBe("1001");
  expect(within(table).getByRole("button", { name: /^\d+ Reach 0$/ })).toBeDefined();
  expect(within(table).getAllByRole("row").length).toBeLessThan(50);
  expect(within(table).queryByRole("button", { name: "Reach 999" })).toBeNull();
  const viewport = table.parentElement!;
  Object.defineProperties(viewport, {
    scrollHeight: { value: runs.length * 44 },
    scrollTo: { value: ({ top }: ScrollToOptions) => fireEvent.scroll(viewport, { target: { scrollTop: top } }) },
  });
  fireEvent.scroll(viewport, { target: { scrollTop: 44 * 500 } });
  const middle = within(table).getByRole("button", { name: /^\d+ Reach 500$/ });
  expect(within(table).queryByRole("button", { name: "Reach 0" })).toBeNull();
  middle.focus();
  fireEvent.keyDown(middle, { key: "End" });
  expect(document.activeElement).toBe(within(table).getByRole("button", { name: /^\d+ Reach 999$/ }));
});

it("names pivot cells from both axes and retains explicit rows without coordinates", () => {
  showRuns({ ...train, runs: [...train.runs, { id: "explicit", label: "Custom reach", values: {}, status: "not_run", state: "not_run", results: [], onRun: 'submit' }] });
  fireEvent.click(screen.getByRole("button", { name: studioName('pivot') }));
  const pivot = within(screen.getByRole("table", { name: studioName('pivot') }));
  const run = pivot.getByRole("button", { name: "Select Rate 0.003 · Seed 1 · Done" });
  fireEvent.click(run);
  expect(run.getAttribute("aria-pressed")).toBe("true");
  const rows = within(screen.getByRole("table", { name: studioName('runs') }));
  expect(rows.getByRole("button", { name: /^\d+ Custom reach$/ })).toBeDefined();
});

// Catches: a result made with other code shown as out of date, or its notice dropped from the listing.
it("lists a current result's version notice without putting the run out of date", () => {
  const receipt: ContentObjectRef = ["a".repeat(64), 1];
  const path = { scope: "feedbax", path: "feedbax/graph.py" };
  const run = {
    ...train.runs[0], status: "succeeded" as const, state: "succeeded" as const,
    results: [{ requestId: "r", jobId: "j", validity: { receipt, state: "current" as const }, notice: {
      code: [{ kind: "source" as const, path, before: "b".repeat(64), after: "c".repeat(64), status: "changed" as const, functions: ["keyed_nodes"] }],
      environment: [{ distribution: "jax", before: "0.7.0", after: "0.7.1" }],
    } }],
  };
  render(<Inspector plan={plan} step={{ ...train, runs: [run] }} onChooseStep={() => {}}
    state={{ ...selectStep(emptyPipelineSelection, "train"), selection: { kind: "rows", stepId: "train", runIds: [run.id] } }} />);
  const reasons = within(screen.getByRole("list", { name: studioName('reason') }));
  expect(reasons.getAllByRole("listitem").map(({ textContent }) => textContent))
    .toEqual(expect.arrayContaining([expect.stringContaining("keyed_nodes"), expect.stringContaining("jax 0.7.0 → 0.7.1")]));
  expect(screen.queryByRole("img", { name: studioRunStatus('stale') })).toBeNull();
});

it("titles the inspector by step and kind, then by the chosen run's values, and reveals a run's problem from its row", () => {
  const reveal = vi.fn();
  const problem = {
    code: "objective_has_no_enabled_terms",
    at: { variant: "default", step: "train", row: "b", path: "/trial_documents/objective/terms", part: { part: "objective", document: "objective" } },
  } as const;
  const rows = (runIds: string[]) => ({ ...selectStep(emptyPipelineSelection, "train"), selection: { kind: "rows" as const, stepId: "train", runIds } });
  const step = { ...train, runs: train.runs.map((run) => run.id === "b" ? { ...run, problems: [problem] } : run) };
  const inspect = (shown: PlanStepView, state: PipelineSelectionState) =>
    <Inspector plan={plan} step={shown} state={state} onReveal={reveal} onChooseStep={() => {}} />;
  const { rerender } = render(inspect(step, selectStep(emptyPipelineSelection, "train")));
  const inspector = within(document.body);
  expect(inspector.getByRole("heading").textContent).toBe("Train arm");
  expect(inspector.getByRole("img", { name: studioName('train') })).toBeDefined();
  expect(inspector.queryByRole("button", { name: /Objective has no enabled terms/ })).toBeNull();
  rerender(inspect(step, rows(["b"])));
  expect(inspector.getByRole("heading").textContent).toBe("Train arm · Rate 0.003 · Seed 1");
  fireEvent.click(inspector.getByRole("button", { name: /^Objective · Objective has no enabled terms/ }));
  expect(reveal).toHaveBeenCalledWith(step.runs[1], expect.objectContaining({ place: problem.at.part, problem }));
  const change = { path: "payload.seed", place: { part: "step", field: "seed" }, before: 0, after: 1 } as const;
  const stale = { ...train, runs: train.runs.map((run) => run.id === "b" ? { ...run, status: "stale" as const, change } : run) };
  rerender(inspect(stale, rows(["b"])));
  fireEvent.click(inspector.getByRole("button", { name: /^Seed · 0 → 1$/ }));
  expect(reveal).toHaveBeenLastCalledWith(stale.runs[1], { name: "Seed", place: change.place, detail: "0 → 1" });
  rerender(inspect({ ...evaluate, runs: [{ ...evaluate.runs[0], label: "default" }] },
    { ...selectStep(emptyPipelineSelection, "eval"), selection: { kind: "rows", stepId: "eval", runIds: ["a"] } }));
  expect(screen.getByRole("heading").textContent).toBe("Test reach");
});

// Catches Made From rows repeating, for a selected step, what its input fields already show.
it("lists what a step's runs are made from only when runs are chosen; what uses them in both cases", () => {
  const inspect = (state: PipelineSelectionState) =>
    <Inspector plan={plan} step={evaluate} state={state} onChooseStep={() => {}} />;
  const { rerender } = render(inspect(selectStep(emptyPipelineSelection, "eval")));
  expect(screen.queryByRole("button", { name: /^Select Made From/ })).toBeNull();
  rerender(inspect({ ...selectStep(emptyPipelineSelection, "eval"), selection: { kind: "rows", stepId: "eval", runIds: ["a"] } }));
  expect(screen.getByRole("button", { name: "Select Made From Train arm 1 of 3" })).toBeDefined();
  render(<Inspector plan={plan} step={train} state={selectStep(emptyPipelineSelection, "train")} onChooseStep={() => {}} />);
  expect(screen.getByRole("button", { name: "Select Used By Test reach 1 of 1" })).toBeDefined();
});

// Catches: an Evaluate's run table that drops what its result records, or draws the attempt's length in milliseconds.
it("draws an Evaluate run's trials, replicates, duration, finish and size in its row", () => {
  const record = { trials: 24, replicates: 3, sizeBytes: 2048, span: { startMs: 0, endMs: 90_000 } };
  showRuns({ ...evaluate, runs: [{ ...evaluate.runs[0], status: "succeeded", state: "succeeded", record }] });
  const row = screen.getByRole("table", { name: studioName('runs') }).querySelector("[data-run]")!;
  const cell = (column: string) => row.querySelector(`[data-run-record="${column}"]`)?.textContent;
  expect(cell("trials")).toBe("24");
  expect(cell("replicates")).toBe("3");
  expect(cell("duration")).toBe(studioDuration(90));
  expect(cell("finished")).toBe(studioDateTime(90_000));
  expect(cell("size")).toBe(studioBytes(2048));
});

it("draws a running run with no share known as an indeterminate bar and its time running", () => {
  vi.spyOn(Date, "now").mockReturnValue(75_000);
  showRuns({ ...evaluate, runs: [{ ...evaluate.runs[0], status: "running", state: "running", runningSinceMs: 15_000 }] });
  const row = screen.getByRole("table", { name: studioName('runs') }).querySelector("[data-run]") as HTMLElement;
  const cell = row.querySelector('[data-run-record="duration"]') as HTMLElement;
  expect(within(cell).getByRole("progressbar").hasAttribute("value")).toBe(false);
  expect(within(cell).getByLabelText(studioName('duration')).textContent).toBe(studioDuration(60));
});

it("draws a running Evaluate's share done and a starting one's wait for memory in its Duration cell", () => {
  const progress = { fraction: 0.4, completed: 0, total: 0 };
  showRuns({ ...evaluate, runs: [
    { ...evaluate.runs[0], status: "running", state: "running", progress, runningSinceMs: 0 },
    { ...evaluate.runs[0], id: "waiting", status: "starting", state: "starting", phase: "waiting_for_memory" },
  ] });
  const [running, waiting] = [...screen.getByRole("table", { name: studioName('runs') }).querySelectorAll("[data-run]")]
    .map((row) => row.querySelector('[data-run-record="duration"]') as HTMLElement);
  expect(within(running).getByRole("progressbar").getAttribute("value")).toBe("0.4");
  expect(waiting.textContent).toBe(studioRunPhase("waiting_for_memory"));
});

it("draws a running Analyze's share done and count, and a starting one's wait for memory, in its Progress column", () => {
  const progress = { fraction: 0.5, completed: 1, total: 2 };
  showRuns({ ...train, kind: "analyze", runs: [
    { ...train.runs[0], status: "running", state: "running", progress, runningSinceMs: 0 },
    { ...train.runs[0], id: "waiting", status: "starting", state: "starting", phase: "waiting_for_memory" },
  ] });
  const [running, waiting] = [...screen.getByRole("table", { name: studioName('runs') }).querySelectorAll("[data-run]")] as HTMLElement[];
  expect(within(running).getByRole("progressbar").getAttribute("value")).toBe("0.5");
  expect(within(running).getByText("1 / 2")).toBeDefined();
  expect(within(waiting).getByText(studioRunPhase("waiting_for_memory")!)).toBeDefined();
});

it("draws a running run's share done, count and time left, and a stopped run's share without times", () => {
  const progress = { fraction: 0.25, completed: 50, total: 200, remaining_seconds: 90 };
  showRuns({ ...train, runs: [
    { ...train.runs[0], status: "running", state: "running", progress, runningSinceMs: 0 },
    { ...train.runs[1], status: "stopped", state: "stopped", progress },
  ] });
  const [running, stopped] = [...screen.getByRole("table", { name: studioName('runs') }).querySelectorAll("[data-run]")] as HTMLElement[];
  expect(within(running).getByRole("progressbar").getAttribute("value")).toBe("0.25");
  expect(within(running).getByText("50 / 200")).toBeDefined();
  expect(within(running).getByLabelText(studioName('remaining')).textContent).toBe(studioDuration(90));
  expect(within(running).queryByLabelText(studioName('duration'))).toBeNull();
  expect(within(stopped).getByRole("progressbar").getAttribute("value")).toBe("0.25");
  expect(within(stopped).queryByLabelText(studioName('remaining'))).toBeNull();
});

it("shows one Run, marked busy, while a Run is being sent", () => {
  render(<StudioRunControls sending commands={[
    bindStudioCommand("run", () => {}), bindStudioCommand("stop", () => {}, { enabled: false }),
  ]} />);
  const runs = screen.getAllByRole("button", { name: studioName('run') });
  expect(runs).toHaveLength(1);
  expect(runs[0].getAttribute("aria-busy")).toBe("true");
});
