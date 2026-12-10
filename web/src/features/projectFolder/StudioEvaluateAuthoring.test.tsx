// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { CheckpointEditor, TrialsEditor } from "./StudioEvaluateAuthoring";
import { studioName } from '@/components/activity/studioVocabulary';

afterEach(cleanup);

// Catches a refused Trials edit printed as a sentence under the field instead of marked on the control it refuses.
it("marks a refused Trials edit on the kind or on the count, never as a line under the field", () => {
  const read = { error: null, refetch: vi.fn() };
  const reason = "Count exceeds the sampler's limit.";
  const { rerender } = render(<TrialsEditor initial={{ kind: "every_condition" }} domain={{ kind: "fixed", conditions: [{ id: "a", name: "Reach 0" }] }}
    read={read} disabled={false} refusal={reason} onSave={() => {}} />);
  expect(screen.getByRole("img", { name: studioName('problem') }).getAttribute("data-app-tip")).toBe(reason);
  expect(screen.getByRole("combobox", { name: studioName('trials') }).getAttribute("aria-describedby")).toBeTruthy();
  expect(screen.queryByRole("alert")).toBeNull();
  rerender(<TrialsEditor initial={{ kind: "sample", count: 20_000 }} domain={{ kind: "sampler" }}
    read={read} disabled={false} refusal={reason} onSave={() => {}} />);
  expect(screen.getByRole("img", { name: studioName('problem') }).getAttribute("data-app-tip")).toBe(reason);
  expect(screen.getByRole("textbox", { name: studioName('sampleCount') }).getAttribute("aria-invalid")).toBe("true");
  expect(screen.queryByRole("alert")).toBeNull();
});

// Catches a Train's rule saved without the clause the author kept, reordered, or with a removed cadence left in.
it("saves a rule of several clauses as typed, and without a cadence once it is removed", () => {
  const onSave = vi.fn();
  render(<CheckpointEditor initial={[{ every: 100 }]} kinds={["clauses"]} name="Checkpoints" disabled={false} onSave={onSave} />);
  const updates = screen.getByRole("textbox", { name: studioName('updates') });
  fireEvent.change(updates, { target: { value: "50, 10" } });
  fireEvent.blur(updates);
  expect(onSave).toHaveBeenLastCalledWith([{ at: 50 }, { at: 10 }, { every: 100 }]);
  fireEvent.click(screen.getByRole("button", { name: studioName('removeCadence') }));
  expect(onSave).toHaveBeenLastCalledWith([{ at: 50 }, { at: 10 }]);
});
