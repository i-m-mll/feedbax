import ELK from 'elkjs/lib/elk.bundled.js';
import { layoutPipelineMap } from '../src/components/pipeline/pipelineMapLayout';
import { mapGroups, mapScene } from '../src/components/pipeline/mapGroups';
import { mapPlacer } from '../src/components/pipeline/pipelineMapPlacement';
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

const elk = new ELK();
const placeMap = mapPlacer(() => elk);

/** What places a map's cards before any has runs or is measured: their places, the wires, and the rule drawn for each input. */
async function drawn(plan: PlanView) {
  const layout = layoutPipelineMap(plan);
  const { cards } = await placeMap(mapScene(layout, mapGroups(layout.steps)), new Map());
  return {
    cards: layout.steps.map(({ id, inputs }) => ({
      id, at: cards.get(id), rules: inputs.flatMap(({ id, subset }) => subset ? [{ id, terms: subset.terms }] : []),
    })),
    wires: layout.edges.map(({ id }) => id).sort(),
  };
}

for await (const line of console) {
  const { saved, names, structure }: Opened = JSON.parse(line);
  console.log(JSON.stringify({
    files: await drawn(withAuthoredSteps({ steps: [], edges: [] }, saved.project, saved)),
    plan: await drawn(projectWindowPlan(saved.project, names, structure, null)),
  }));
}
