import { groupText } from '@/components/pipeline/mapGroups';
import type { PlanStepView, PlanView } from './planView';

function byLabel(a: PlanStepView, b: PlanStepView) {
  return a.label.localeCompare(b.label, undefined, { numeric: true }) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0);
}

/** The steps each step reads, through its inputs or through its runs' edges. */
function stepSources(steps: readonly PlanStepView[], edges: PlanView['edges']) {
  const sources = new Map(steps.map((step) => [step.id, new Set(step.inputs.flatMap(({ sourceStepId }) =>
    sourceStepId && sourceStepId !== step.id ? [sourceStepId] : []))]));
  for (const { from, to } of edges) if (from.stepId !== to.stepId) sources.get(to.stepId)?.add(from.stepId);
  return sources;
}

/**
 * The steps in dependency order: each after the steps it reads. Steps are taken in label order, each preceded by
 * those of its sources not yet listed, so that a step's lineage stays together and the order does not change as runs
 * are read.
 */
export function dependencyOrder(steps: readonly PlanStepView[], edges: PlanView['edges']): PlanStepView[] {
  const byId = new Map(steps.map((step) => [step.id, step]));
  const sources = stepSources(steps, edges);
  const listed = new Set<string>();
  const order: PlanStepView[] = [];
  function list(step: PlanStepView) {
    if (listed.has(step.id)) return;
    listed.add(step.id);
    const read = [...sources.get(step.id)!].flatMap((id) => byId.get(id) ?? []).sort(byLabel);
    for (const source of read) list(source);
    order.push(step);
  }
  for (const step of [...steps].sort(byLabel)) list(step);
  return order;
}

/**
 * For each step whose label another step shares, a label that tells it apart from them: its group, or the name of a
 * step it reads or that reads it, the first of these that none of the others has; failing all, its place among them.
 */
export function distinguishingLabels(steps: readonly PlanStepView[], edges: PlanView['edges']): ReadonlyMap<string, string> {
  const labels = new Map(steps.map(({ id, label }) => [id, label]));
  const sources = stepSources(steps, edges);
  const readers = new Map(steps.map(({ id }) => [id, new Set<string>()]));
  for (const [id, read] of sources) for (const source of read) readers.get(source)?.add(id);
  const named = (ids: ReadonlySet<string>) => [...ids].flatMap((id) => labels.get(id) ?? [])
    .sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
  const namesakes = new Map<string, PlanStepView[]>();
  for (const step of steps) namesakes.set(step.label, [...namesakes.get(step.label) ?? [], step]);
  const distinct = new Map<string, string>();
  for (const shared of namesakes.values()) {
    if (shared.length < 2) continue;
    const context = new Map(shared.map((step) => [step.id, [
      ...step.group?.length ? [groupText(step.group)] : [], ...named(sources.get(step.id)!), ...named(readers.get(step.id)!),
    ]]));
    shared.forEach((step, index) => {
      const others = new Set(shared.flatMap(({ id }) => id === step.id ? [] : context.get(id)!));
      distinct.set(step.id, context.get(step.id)!.find((label) => !others.has(label)) ?? String(index + 1));
    });
  }
  return distinct;
}
