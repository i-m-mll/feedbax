import { expect, jobTimeout, storeSettings, test } from './fixtures/studio';
import { runStep } from './fixtures/page';
import { studioFormat, studioName } from '../../src/components/activity/studioVocabulary';
import type { StudioJobSubmission } from '../../src/generated/studioContracts';
import { mapCard, mapStep, runProjectFixture } from './fixtures/canonicalTrain';

// Catches: no Run on a step whose inputs have not run, a Train started without the question, a Cancel that still
// submits, a chain that needs a second click, and a Run that stays enabled once everything is Done.
test('Run on an Analyze with nothing run asks once about its Train, then brings the chain to Done', { tag: '@jobs' },
  async ({ page, request, studio }) => {
    const project: string = JSON.parse(await runProjectFixture(
      'web.e2e.studio.fixtures.canonical_evaluate', 'seed-mean-figure', studio.home, 'run-upstream',
    ));
    const runPath = `/api/projects/${encodeURIComponent(project)}/train-runs`;
    const submitted: string[] = [];
    page.on('request', (sent) => {
      if (sent.method() === 'POST' && new URL(sent.url()).pathname === runPath) submitted.push(sent.url());
    });
    await page.goto('/?project=' + encodeURIComponent(project));
    await mapStep(page, 'analyze').click();
    const run = page.getByRole('button', { name: studioName('run'), exact: true }).first();
    await expect(run).toBeEnabled();

    const confirmation = page.getByRole('dialog', { name: studioName('startLongRuns'), exact: true });
    await run.click();
    const trains = confirmation.locator('li[data-run-id]');
    await expect(trains).toHaveCount(1);
    await expect(trains).toHaveAttribute('data-run-id', /"train"/);
    await expect(trains).toContainText(studioName('train'));
    await expect(trains).toContainText(studioFormat('notRunBefore'));
    await confirmation.getByRole('button', { name: studioName('cancel'), exact: true }).click();
    await expect(confirmation).toBeHidden();
    expect(submitted).toEqual([]);
    const jobs = await request.get('/api/jobs', { params: { project } });
    expect(jobs.ok(), await jobs.text()).toBe(true);
    expect((await jobs.json()).jobs).toEqual([]);
    await expect(mapCard(page, 'analyze').locator('[data-status-mark="waiting"]')).not.toHaveCount(0);

    await run.click();
    const admitted = page.waitForResponse((response) =>
      response.request().method() === 'POST' && new URL(response.url()).pathname === runPath);
    await confirmation.getByRole('button', { name: studioName('start'), exact: true }).click();
    const response = await admitted;
    expect(response.status(), await response.text()).toBe(202);
    const { items } = await response.json() as StudioJobSubmission;
    expect(items.filter(({ disposition }) => disposition !== 'admitted')).toEqual([]);
    for (const step of ['train', 'baseline', 'analyze']) {
      await expect(mapCard(page, step).locator('[data-status-mark="succeeded"]')).not.toHaveCount(0, { timeout: jobTimeout * 3 });
      await expect(mapCard(page, step).locator('[data-status-mark="not_run"]')).toHaveCount(0);
    }
    expect(submitted).toHaveLength(1);
    await expect(run).toBeDisabled();
  });

// Catches: the second question's answer replacing the first's, so that the Service asks about the Trains again and the
// two questions alternate without end; and a long run listed without why it is long.
test('a Run that needs Trains and other long runs asks about each once, then starts them', { tag: '@jobs' },
  async ({ page, studio }, info) => {
    await storeSettings(studio.origin, { longRunThreshold: 0 });
    const project: string = JSON.parse(await runProjectFixture(
      'web.e2e.studio.fixtures.canonical_evaluate', 'seed-swept-mean-figure', studio.home, 'run-two-questions',
    ));
    const path = `/api/projects/${encodeURIComponent(project)}`;
    await page.goto('/?project=' + encodeURIComponent(project));
    await runStep(page, path, 'train', { firstRow: true });
    await runStep(page, path, 'baseline', { firstRow: true });

    await mapStep(page, 'analyze').click();
    await page.getByRole('button', { name: studioName('run'), exact: true }).first().click();
    const confirmation = page.getByRole('dialog', { name: studioName('startLongRuns'), exact: true });
    const runs = confirmation.locator('li[data-run-id]');
    const start = confirmation.getByRole('button', { name: studioName('start'), exact: true });
    const shoot = async (name: string) => {
      const path = info.outputPath(`${name}.png`);
      await confirmation.screenshot({ path, animations: 'disabled' });
      await info.attach(name, { path, contentType: 'image/png' });
    };
    await expect(runs).toHaveCount(1);
    await expect(runs).toHaveAttribute('data-run-id', /"train"/);
    await shoot('trains');
    await start.click();
    await expect(runs).toHaveAttribute('data-run-id', /"baseline"/);
    await expect(runs).toHaveCount(1);
    await expect(runs).toContainText(studioFormat('otherRunTook', { duration: '' }).trim());
    await shoot('other-runs');
    const admitted = page.waitForResponse((response) =>
      response.request().method() === 'POST' && new URL(response.url()).pathname === `${path}/train-runs`);
    await start.click();
    const response = await admitted;
    expect(response.status(), await response.text()).toBe(202);
    await expect(confirmation).toBeHidden();
    await expect(mapCard(page, 'analyze').locator('[data-status-mark="succeeded"]')).toHaveCount(2, { timeout: jobTimeout * 3 });
  });
