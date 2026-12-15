import { expect, type APIRequestContext, type Page, type TestInfo } from '@playwright/test';
import type { StudioActivityJob, StudioJobSnapshot, StudioJobSubmission } from '../../../src/generated/studioContracts';
import { jobTimeout } from './studio';
import { drawnRunLabel, mapStep, runName, runProjectFixture } from './canonicalTrain';
import { authorFirstTrain } from './firstTrainAuthoring';
import { palette, post } from './page';
import { activate, tabTo } from './studioKeyboard';
import { storedMembers } from './stored';
import { pointedIntervals, metricPlot } from './metricPlot';
import { hostPid, processExists } from './studioRecovery';
import type { Studio } from './studio';
import { studioName } from '../../../src/components/activity/studioVocabulary';

export async function authorAndRecoverTrain(page: Page, request: APIRequestContext, info: TestInfo, studio: Studio) {
  const totalUpdates = 20000;
  const { home } = studio;
  // Softmax keeps the total force at one, regardless of training.
  const authored = await authorFirstTrain(page, request, totalUpdates, { activation: 'softmax' });
  const { saved, projectPath, plan, savedProject, plantId, task, reach } = authored;
  const project = saved.project_id;
  const observe = async (action: string, ...args: string[]) =>
    JSON.parse(await runProjectFixture('web.e2e.studio.fixtures.managed_lifecycle', action, home, project, ...args));
  const declared = await observe('declare-variants', saved.revision);
  await page.reload();
  await expect(page.getByRole('combobox', { name: studioName('variant'), exact: true })).toHaveText('Baseline');
  const current = await savedProject();
  expect(current.revision).toBe(declared.revision);
  expect(storedMembers(current)).toEqual(storedMembers(saved));

  const settled = await plan(current.revision);
  const row = settled.rows.find(({ key }) => key.variant === 'base' && key.step === 'train')!;
  expect(row).toMatchObject({ key: { row: 'default' }, status: 'not_run', attempts: [] });
  expect(settled.rows.map(({ request_id }) => request_id)).toEqual([row.request_id, row.request_id]);
  const jobs = async () => {
    const response = await request.get('/api/jobs', { params: { project } });
    expect(response.ok(), await response.text()).toBe(true);
    return (await response.json() as StudioJobSnapshot).jobs;
  };
  const job = async (id: string) => (await jobs()).find(({ job_id }) => job_id === id);
  const runs = page.getByRole('tabpanel', { name: studioName('runs'), exact: true });
  const results = page.getByRole('tabpanel', { name: studioName('results'), exact: true });
  const loss = metricPlot(results, 'train_loss').getByRole('img');
  const marks = (id: string) => loss.locator(`path[data-attempt="${id}"]`);
  const intervalCount = async (id: string) => (await pointedIntervals(loss)).filter(({ attempt }) => attempt === id).length;
  const selectRun = async () => {
    await activate(page, mapStep(page, 'train'));
    await page.keyboard.press('Meta+1');
    await activate(page, runs.getByRole('table', { name: studioName('runs'), exact: true }).getByRole('button', { name: runName(drawnRunLabel(settled.window_map!, row.key)) }));
  };
  const openRun = async () => {
    await expect(runs.getByRole('button', { name: studioName('openRun'), exact: true })).toBeEnabled();
    await palette(page, 'openRun');
  };

  await selectRun();
  const submitting = post(page, projectPath + '/train-runs');
  await palette(page, 'run');
  const admission = await submitting;
  expect(admission.status(), await admission.text()).toBe(202);
  expect(admission.request().postDataJSON()).toMatchObject({ revision: current.revision, run_keys: [row.key] });
  const { items } = await admission.json() as StudioJobSubmission;
  expect(items).toMatchObject([{ disposition: 'admitted', job_id: expect.any(String) }]);
  const initial = items[0].job_id!;
  await openRun();
  await expect(marks(initial)).toBeAttached({ timeout: jobTimeout });
  expect(await job(initial)).toMatchObject({ request_id: row.request_id, status: 'running' });
  const stopping = post(page, '/api/jobs/stop');
  await page.keyboard.press('Meta+Period');
  const stop = await stopping;
  expect(stop.status(), await stop.text()).toBe(202);
  expect(stop.request().postDataJSON()).toEqual({ job_ids: [initial], mode: 'checkpoint' });
  await expect.poll(async () => (await job(initial))?.status, { timeout: jobTimeout }).toBe('stopped');
  const checkpoint = await observe('checkpoint', initial);
  expect(checkpoint.completed_updates).toBeGreaterThan(0);
  expect(checkpoint.completed_updates).toBeLessThan(totalUpdates);
  const previousLossCount = await intervalCount(initial);
  expect(previousLossCount).toBeGreaterThan(0);

  const activityButton = page.getByRole('button', { name: /^Activity( \d+)?$/ });
  await activate(page, activityButton);
  const activity = page.getByRole('region', { name: studioName('activity'), exact: true });
  const resuming = post(page, `${projectPath}/jobs/${initial}/resume`);
  await activate(page, activity.getByRole('button', { name: studioName('resume'), exact: true }));
  const resume = await resuming;
  expect(resume.status(), await resume.text()).toBe(202);
  const continued = await resume.json() as StudioActivityJob;
  expect(continued).toMatchObject({ project_id: project, request_id: row.request_id, continues: initial, run_key: items[0].run_key });
  expect(continued.job_id).not.toBe(initial);
  const resumed = continued.job_id;
  const binding = await observe('resume', initial, resumed);
  expect(binding.checkpoint).toEqual(checkpoint);
  await activate(page, activity.getByRole('button', { name: studioName('close'), exact: true }));
  await expect.poll(async () => (await job(resumed))?.status, { timeout: jobTimeout }).toBe('running');

  await studio.stopBackend();
  const footer = page.locator('[data-studio-focus-region="bottom"]');
  await expect(footer.getByRole('alert').filter({ hasText: 'Service unreachable' })).toBeVisible();
  await expect(page.getByRole('alert').filter({ hasText: 'Service unreachable' })).toHaveCount(1);
  const retry = footer.getByRole('alert').getByRole('button', { name: studioName('retry'), exact: true });
  await activate(page, retry);
  await expect(page.getByRole('alert').filter({ hasText: 'Service unreachable' })).toHaveCount(1);
  await tabTo(page, retry);
  await studio.startBackend();
  // A live event stream can reconnect and remove the Retry control as soon as the backend is up.
  const retriedAfterRestart = await retry.evaluateAll(([button]) => button === document.activeElement);
  if (retriedAfterRestart) {
    await page.keyboard.press('Enter');
  }
  await expect(footer.getByRole('alert').filter({ hasText: 'Service unreachable' })).toHaveCount(0);
  expect(await hostPid(home)).toBe(binding.host);
  expect(await job(resumed)).toMatchObject({ status: 'running', request_id: row.request_id });

  process.kill(binding.host, 'SIGKILL');
  await expect.poll(() => processExists(binding.host)).toBe(false);
  const replacementHost = await hostPid(home);
  expect(replacementHost).not.toBe(binding.host);
  await page.reload();
  await selectRun();
  await openRun();
  await expect(footer.getByRole('alert')).toHaveCount(0);
  await expect(marks(initial)).toBeAttached();
  await expect(marks(resumed)).toBeAttached({ timeout: jobTimeout });
  await expect.poll(async () => (await job(resumed))?.status, { timeout: jobTimeout }).toBe('succeeded');
  expect(await intervalCount(initial)).toBeGreaterThanOrEqual(previousLossCount);
  const final = (await plan(current.revision)).rows.find(({ key }) => key.variant === 'base' && key.step === 'train')!;
  expect(final.attempts.map(({ job_id }) => job_id)).toEqual([initial, resumed]);
  expect(final.result).toMatchObject({
    job_id: resumed, request_id: row.request_id,
    progress: { fraction: 1, completed: totalUpdates, total: totalUpdates },
    receipt: await observe('completed', initial, resumed),
  });
  expect(await savedProject()).toMatchObject({ project_id: project, revision: current.revision, project: current.project });
  await info.attach('first Train checkpoint and restart', {
    body: JSON.stringify({
      initial, resumed, checkpoint, oldHost: binding.host, replacementHost, retriedAfterRestart, result: final.result,
    }),
    contentType: 'application/json',
  });
  return { home, project, projectPath, plantId, task, reach, stopped: initial, trained: final.result! };
}
