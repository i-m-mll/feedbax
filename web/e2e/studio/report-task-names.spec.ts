import { expect, jobTimeout, test } from './fixtures/studio';
import { mapStep, runProjectFixture } from './fixtures/canonicalTrain';
import { openView, palette } from './fixtures/page';
import { activate } from './fixtures/studioKeyboard';
import { studioName, studioRunStatus } from '../../src/components/activity/studioVocabulary';

test('reruns a Report when the Task signal it prints is renamed', { tag: '@jobs' }, async ({ page, request, studio }) => {
  const project: string = JSON.parse(await runProjectFixture(
    'web.e2e.studio.fixtures.report_task_names', 'seed', studio.home, 'report-task-names',
  ));
  const path = '/api/projects/' + project;
  const url = '/?project=' + encodeURIComponent(project);
  const report = page.getByRole('tabpanel', { name: studioName('document'), exact: true });
  const status = report.getByRole('status');

  async function openReport() {
    await page.goto(url);
    await activate(page, mapStep(page, 'report'));
    await openView(page, 'document');
    await expect(status).toBeVisible();
  }

  async function runReport() {
    const running = page.waitForResponse((response) =>
      response.request().method() === 'POST' && new URL(response.url()).pathname === path + '/train-runs');
    await palette(page, 'run');
    const admission = await running;
    expect(admission.status(), await admission.text()).toBe(202);
    await expect(status).toHaveText(studioRunStatus('succeeded'), { timeout: jobTimeout });
  }

  async function expectAxis(title: string) {
    const result = report.getByRole('button', { name: studioName('result'), exact: true });
    if (await result.getAttribute('aria-expanded') !== 'true') await activate(page, result);
    const plot = report.frameLocator('iframe[aria-label="Report"]').locator('.ytitle');
    await expect(plot).toHaveText(title, { timeout: 20000 });
  }

  await openReport();
  await runReport();
  await expectAxis('Requested target (m)');

  const snapshot = await request.post(path + '/op/readProject', { data: {} });
  expect(snapshot.ok(), await snapshot.text()).toBe(true);
  const { revision } = await snapshot.json();
  const renamed = await request.post(path + '/op/readTrialAuthoring', { data: {
    revision, run: { variant: 'default', step: 'rollout', row: 'default' },
    change: { kind: 'structure', changes: [
      { op: 'rename', member: 'signal', id: 'target_pos', name: 'Renamed target' },
    ] },
  } });
  expect(renamed.ok(), await renamed.text()).toBe(true);
  const { files } = await renamed.json();
  const saved = await request.patch(path, { data: { revision, files } });
  expect(saved.ok(), await saved.text()).toBe(true);

  await openReport();
  await expect(status).toHaveText(studioRunStatus('stale'));
  await runReport();
  await expectAxis('Renamed target (m)');
});
