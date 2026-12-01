import { layoutPipelineMap } from '../src/components/pipeline/pipelineMapLayout';
import type { PlanView } from '../src/features/pipeline/planView';
import type { VariantNames } from '../src/features/projectFolder/memberLabels';
import { projectWindowPlan, withAuthoredSteps } from '../src/features/projectFolder/projectWindowPlan';
import type { StudioPlanStructure, StudioProjectSnapshot } from '../src/generated/studioContracts';

// Reads one project per line, and prints the map Studio draws from its files and the one it draws from its plan.

interface Opened {
  saved: Pick<StudioProjectSnapshot, 'project' | 'composed'>;
  names: VariantNames;
  structure: StudioPlanStructure;
}

/** What places a map's cards before any has runs: its columns, its wires, and the rule drawn for each input. */
function drawn(plan: PlanView) {
  const { columns, edges } = layoutPipelineMap(plan);
  return {
    columns: columns.map((steps) => steps.map(({ id, inputs }) =>
      ({ id, rules: inputs.flatMap(({ id, subset }) => subset ? [{ id, terms: subset.terms }] : []) }))),
    wires: edges.map(({ id }) => id).sort(),
  };
}

for await (const line of console) {
  const { saved, names, structure }: Opened = JSON.parse(line);
  console.log(JSON.stringify({
    files: drawn(withAuthoredSteps({ steps: [], edges: [] }, saved.project, saved)),
    plan: drawn(projectWindowPlan(saved.project, names, structure, null)),
  }));
}
