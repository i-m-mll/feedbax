import { expect, test } from './fixtures/studio';
import type { Page } from '@playwright/test';
import { runProjectFixture } from './fixtures/canonicalTrain';
import { chooseStepKind } from './fixtures/studioKeyboard';
import { holdPlan } from './fixtures/heldRequest';
import { analysisDocumentSchemaId } from '../../src/generated/studioContracts';
import { studioName } from '../../src/components/activity/studioVocabulary';

const steps = (page: Page) => page.getByRole('tree', { name: studioName('steps'), exact: true });
const stepRow = (page: Page, name: RegExp) => steps(page).getByRole('treeitem', { name });

test('the selected step is still selected after a reload', async ({ page, studio }) => {
  const project: string = JSON.parse(await runProjectFixture('web.e2e.studio.fixtures.canonical_evaluate', 'seed', studio.home, 'reload'));
  await page.goto('/?project=' + encodeURIComponent(project));
  await expect(stepRow(page, /^Baseline\b/)).toHaveAttribute('aria-selected', 'true');
  await stepRow(page, /^Train\b/).click();
  await expect(stepRow(page, /^Train\b/)).toHaveAttribute('aria-selected', 'true');
  await page.reload();
  await expect(stepRow(page, /^Train\b/)).toHaveAttribute('aria-selected', 'true');
  await expect(stepRow(page, /^Baseline\b/)).not.toHaveAttribute('aria-selected', 'true');
});

test('a new Analyze step is listed in the drawer as soon as it is made', async ({ page, request, studio }) => {
  const project: string = JSON.parse(await runProjectFixture('web.e2e.studio.fixtures.canonical_evaluate', 'seed', studio.home, 'new-analyze'));
  await page.goto('/?project=' + encodeURIComponent(project));
  await stepRow(page, /^Baseline\b/).click();
  await expect(stepRow(page, /^Analyze\b/)).toHaveCount(0);
  const { revision } = await (await request.post(`/api/projects/${project}/op/readProject`, { data: {} })).json() as { revision: string };
  // The new revision's plan is held: a slow plan read must not keep the new step out of the drawer.
  const plan = await holdPlan(page, `/api/projects/${project}`, ({ searchParams }) => searchParams.get('revision') !== revision);
  await page.getByRole('complementary', { name: studioName('mapDrawer'), exact: true }).getByRole('button', { name: studioName('newStep'), exact: true }).click();
  await chooseStepKind(page, 'Analyze');
  await plan.sent;
  await expect(stepRow(page, /^Analyze\b/)).toHaveAttribute('aria-selected', 'true');
  plan.release();
});

test('an Analyze step made again after a failed attempt leaves no unread Analysis document', async ({ page, request, studio }) => {
  const project: string = JSON.parse(await runProjectFixture('web.e2e.studio.fixtures.canonical_evaluate', 'seed', studio.home, 'retry-analyze'));
  await page.goto('/?project=' + encodeURIComponent(project));
  await stepRow(page, /^Baseline\b/).click();
  let failed = false;
  await page.route(`**/api/projects/${project}/op/createProjectFiles`, (route) => {
    if (failed || !route.request().postData()?.includes('"kind":"step"')) return route.fallback();
    failed = true;
    return route.abort();
  });
  const newStep = page.getByRole('complementary', { name: studioName('mapDrawer'), exact: true }).getByRole('button', { name: studioName('newStep'), exact: true });
  await newStep.click();
  await chooseStepKind(page, 'Analyze');
  await expect.poll(() => failed).toBe(true);
  await stepRow(page, /^Baseline\b/).click();
  await newStep.click();
  await chooseStepKind(page, 'Analyze');
  await expect(stepRow(page, /^Analyze\b/)).toHaveCount(1);
  const { project: saved } = await (await request.post(`/api/projects/${project}/op/readProject`, { data: {} })).json() as {
    project: { documents: Record<string, { schema: string }>; steps: Record<string, { base: { document?: string } }> };
  };
  const read = new Set(Object.values(saved.steps).map(({ base }) => base.document));
  const analyses = Object.keys(saved.documents).filter((name) => saved.documents[name].schema === analysisDocumentSchemaId);
  expect(analyses.filter((name) => !read.has(name))).toEqual([]);
});
