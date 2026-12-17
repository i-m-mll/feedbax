import { expect, test } from './fixtures/studio';
import type { Page } from '@playwright/test';
import {
  analysisDocumentSchemaId, type NoSpace, type StudioJobSubmission, type StudioPlannedOutputs, type StudioProjectSnapshot,
} from '../../src/generated/studioContracts';
import { mapStep, runProjectFixture } from './fixtures/canonicalTrain';
import { payloadOf } from './fixtures/stored';
import { studioAccessibleName, studioBytes, studioName, studioRunStatus } from '../../src/components/activity/studioVocabulary';
import { runsPanel, tab, windowInspector } from './fixtures/page';

const problems = (page: Page) => page.getByRole('dialog', { name: studioName('problems'), exact: true });

// Catches a space refusal that names outputs that could be not kept and is drawn only as a tooltip, or also as one; a
// refused step whose full card has no Can't run mark that opens its Problems; a Problems list that does not name the
// outputs by label and size; and a candidate whose Show Keep, from the list or from the palette, does
// not put the keyboard on that output's own Keep: an Evaluate output's in its step's Outputs, or an Analyze node's in
// the Inspector. The Run is answered by an intercepted refusal, so no volume needs to be short.
test('a space refusal lists in its step\'s Problems the outputs that could be not kept, and Show Keep reaches each one\'s Keep', async ({ page, request, studio }) => {
  const project: string = JSON.parse(await runProjectFixture('web.e2e.studio.fixtures.keep_result', 'seed', studio.home, 'space-refusal'));
  const path = '/api/projects/' + project;
  const snapshot = await (await request.post(path + '/op/readProject', { data: {} })).json() as StudioProjectSnapshot;
  const align = payloadOf(snapshot, 'velocity-analysis', analysisDocumentSchemaId).operations!.align.label!;
  const planned = await request.post(path + '/result-keeping/planned-outputs', {
    data: { revision: snapshot.revision, variant: 'default', step: 'baseline' },
  });
  expect(planned.ok(), await planned.text()).toBe(true);
  const field = (await planned.json() as StudioPlannedOutputs).outputs.find(({ label }) => label !== undefined)!;
  const row = (step: string) => ({ variant: 'default', step, row: 'default' });
  const refusal: NoSpace = {
    code: 'no_space', at: { variant: 'default', step: 'analyze' }, kept: 3_000_000, store: 1_000_000, held: 0, host: 10 ** 12,
    failed: 0, outputs: [
      { at: row('baseline'), output: field.name, label: field.label, size: 2_000_000 },
      { at: { ...row('analyze'), part: { part: 'analysis', element: 'align', name: align } }, output: 'dataset', size: 1_000_000 },
    ],
  };
  const answer: StudioJobSubmission = {
    id: 'refused', token: 'refused', project_id: project,
    items: [{ run_key: `${JSON.stringify(['default', 'analyze', 'default'])}/elements/align`, disposition: 'rejected', reason: refusal }],
  };
  await page.route((url) => url.pathname === path + '/train-runs', (route) => route.request().method() === 'POST'
    ? route.fulfill({ status: 202, json: answer }) : route.fallback());

  await page.goto('/?project=' + encodeURIComponent(project));
  await mapStep(page, 'analyze').click();
  await tab(page, 'runs').click();
  await runsPanel(page).getByRole('button', { name: studioName('run'), exact: true }).click();
  // The step's card, full on this map, reads Can't run with no text of its own, and its mark opens the Problems.
  const mark = page.locator('[data-map-step="analyze"]').getByRole('button', { name: studioRunStatus('cannot_run'), exact: true });
  await expect(mark).toBeVisible();
  await expect(mark).not.toHaveAttribute('aria-description');

  await mark.click();
  const candidates = problems(page).getByRole('list', { name: studioName('outputs'), exact: true }).getByRole('button');
  const [baseline, analyze] = [await stepLabel(page, 'baseline'), await stepLabel(page, 'analyze')];
  await expect(candidates).toHaveText([
    `${field.label} · ${baseline} · ${studioBytes(2_000_000)}`, `${align} · ${analyze} · ${studioBytes(1_000_000)}`,
  ]);
  await candidates.first().click();
  await expect(problems(page)).toBeHidden();
  await expect(page.getByRole('checkbox', { name: studioAccessibleName('keep', field.label!), exact: true })).toBeFocused();

  await mark.click();
  await candidates.nth(1).click();
  await expect(windowInspector(page).getByRole('checkbox', { name: studioName('keep'), exact: true })).toBeFocused();

  await mapStep(page, 'baseline').click();
  await page.keyboard.press('ControlOrMeta+K');
  const palette = page.getByRole('dialog', { name: studioName('commandPalette') });
  await page.keyboard.type(`${studioName('showKeep')} ${field.label}`);
  await palette.getByRole('option', { name: new RegExp(`^${studioName('showKeep')} ${field.label} · ${baseline}\\b`) }).click();
  await expect(page.getByRole('checkbox', { name: studioAccessibleName('keep', field.label!), exact: true })).toBeFocused();
});

async function stepLabel(page: Page, step: string) {
  return (await page.locator(`[data-map-step="${step}"] [data-step-name]`).textContent())!;
}
