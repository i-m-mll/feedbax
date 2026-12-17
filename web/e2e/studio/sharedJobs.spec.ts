import { expect, jobTimeout, test } from './fixtures/studio';
import { hostCommand } from './fixtures/host';
import { type APIRequestContext, type Page } from '@playwright/test';
import type {
  StudioActivityJob,
  StudioJobSnapshot,
  StudioJobSubmission,
} from '../../src/generated/studioContracts';
import { observeJobStreams } from './observeJobStreams';
import { fixture, mapStep, openResultsSlot, runName, seedManagedProject } from './fixtures/canonicalTrain';
import { metricPlot } from './fixtures/metricPlot';
import { studioName, studioRunStatus } from '../../src/components/activity/studioVocabulary';

const rates = ['0.0003', '0.0004', '0.0005', '0.0006', '0.0007', '0.0008'];

/** The run's row label: Activity records a run as `<step> · <row label>`, and its step's Runs table names it by the row. */
function rowLabel(job: { label: string; stage_id: string }) {
  return job.label.slice(`${job.stage_id} · `.length);
}

function row(page: Page, job: { label: string; stage_id: string }) {
  return page.locator('[data-slot="primary"]').getByRole('table', { name: studioName('runs'), exact: true }).getByRole('row').filter({
    has: page.getByRole('button', { name: runName(rowLabel(job)) }),
  });
}

function post(page: Page, path: string) {
  return page.waitForResponse((response) =>
    response.request().method() === 'POST' && new URL(response.url()).pathname === path,
  );
}

async function projectJobs(request: APIRequestContext, project: string) {
  const response = await request.get('/api/jobs', { params: { project } });
  expect(response.ok(), await response.text()).toBe(true);
  return (await response.json() as StudioJobSnapshot).jobs;
}

test('shares live Jobs across windows and observes the four-slot queue', { tag: '@jobs' }, async ({
  page, context, request, baseURL, studio,
}, testInfo) => {
  if (!baseURL) throw new Error('The real Studio origin is required');
  const { snapshot, projectPath, configuration } = await seedManagedProject(request, await fixture('ordinary-files', '6000', ...rates));
  const projectId = snapshot.project_id;
  const observer = await observeJobStreams(baseURL);
  const jobs = () => projectJobs(request, projectId);
  const second = await context.newPage();
  try {
    const open = async (window: Page) => {
      await window.goto(observer.origin + '/?project=' + projectId);
      await mapStep(window, 'train').click();
      await window.getByRole('tab', { name: studioName('runs'), exact: true }).click();
    };
    await open(page);
    const home = studio.home;
    const slots = Number(await hostCommand(home, 'print(host.policy()["compute"])'));
    expect(slots).toBe(4);

    const submitted = post(page, projectPath + '/train-runs');
    await page.getByRole('button', { name: studioName('run'), exact: true }).click();
    const admission = await submitted;
    expect(admission.status(), await admission.text()).toBe(202);
    const { items } = await admission.json() as StudioJobSubmission;
    expect(items.map((item) => item.disposition)).toEqual(rates.map(() => 'admitted'));

    await expect.poll(async () => {
      const current = await jobs();
      return [
        current.filter((job) => job.status === 'starting' || job.status === 'running').length,
        current.filter((job) => job.status === 'queued').length,
      ];
    }, { timeout: jobTimeout }).toEqual([slots, rates.length - slots]);
    const initial = await jobs();
    const queued = initial.filter((job) => job.status === 'queued');
    const first = initial.find((job) => job.status === 'running' || job.status === 'starting')!;
    await expect(row(page, first).getByRole('progressbar')).toHaveAttribute('value', /[1-9]/, {
      timeout: jobTimeout,
    });
    await expect(row(page, first).getByLabel(studioName('remaining'), { exact: true })).toBeVisible({ timeout: jobTimeout });

    await expect.poll(() => observer.subscriptions().map((stream) => stream.projects)).toEqual([[projectId]]);
    const streamed = () => observer.subscriptions().map(({ projects }) => [...projects].sort());
    const established = streamed();
    await open(second);
    await expect.poll(streamed).toEqual(established);
    for (const job of queued) {
      expect(job.reason).toBeTruthy();
      for (const window of [page, second]) {
        await expect(row(window, job).getByText(studioRunStatus('queued'), { exact: true })).toBeVisible();
      }
    }
    await row(second, first).getByRole('button', { name: runName(rowLabel(first)) }).click();
    await openResultsSlot(second);
    await expect(metricPlot(second, 'train_loss').getByRole('img').locator('path[data-attempt]').first()).toBeAttached();

    await page.reload();
    const activity = page.getByRole('region', { name: studioName('activity'), exact: true });
    // With runs live, the button's name is what it reads: its name and their count.
    await page.getByRole('button', { name: /^Activity \d+$/ }).click();
    const selected = activity.getByRole('region', { name: configuration.project, exact: true })
      .locator(`[data-job="${first.job_id}"]`);
    const stopping = post(page, '/api/jobs/stop');
    await selected.getByRole('button', { name: studioName('stop'), exact: true }).click();
    expect((await stopping).ok()).toBe(true);

    const secondActivity = second.getByRole('region', { name: studioName('activity'), exact: true });
    await second.getByRole('button', { name: /^Activity( \d+)?$/ }).click();
    const secondAttempt = (jobId: string) => secondActivity.getByRole('region', { name: configuration.project, exact: true })
      .locator(`[data-job="${jobId}"]`);
    const resume = secondAttempt(first.job_id).getByRole('button', { name: studioName('resume'), exact: true });
    await expect(resume).toBeEnabled({ timeout: jobTimeout });
    const stopped = (await jobs()).find((job) => job.job_id === first.job_id);
    expect(stopped).toMatchObject({ status: 'stopped', can_resume: true });
    expect(stopped?.progress?.completed).toBeGreaterThan(0);
    await page.close();
    await expect.poll(streamed).toEqual(established);

    const resumed = post(second, `/api/projects/${first.project_id}/jobs/${first.job_id}/resume`);
    await resume.click();
    const continuation = await resumed;
    expect(continuation.status(), await continuation.text()).toBe(202);
    const attempt = await continuation.json() as StudioActivityJob;
    expect(attempt).toMatchObject({
      continues: first.job_id,
      run_key: first.run_key,
      request_id: first.request_id,
    });
    expect(attempt.job_id).not.toBe(first.job_id);

    // The other admitted rows may still be starting their workers; wait for one to run.
    const runningSibling = async () =>
      (await jobs()).find((job) => job.status === 'running' && job.run_key !== first.run_key);
    await expect.poll(async () => (await runningSibling())?.status, { timeout: jobTimeout }).toBe('running');
    const sibling = (await runningSibling())!;
    const forced = post(second, '/api/jobs/stop');
    await secondAttempt(sibling.job_id).getByRole('button', { name: studioName('forceStop'), exact: true }).click();
    expect((await forced).ok()).toBe(true);
    await expect.poll(async () =>
      (await jobs()).find((job) => job.job_id === sibling.job_id)?.outcome?.outcome,
    ).toBe('stopped');

    const interruptedId = await hostCommand(home, `
import os
import signal
import time

seconds, project, *exclude = sys.argv[2:]
deadline = time.monotonic() + float(seconds)
while time.monotonic() < deadline:
    for row in host.jobs(project=project):
        if row["id"] in exclude or row["state"] != "running" or not row["checkpoint"] or row["stop_mode"]:
            continue
        pid = row["worker_pid"]
        if pid <= 1 or os.getpgid(pid) != pid:
            raise RuntimeError("The isolated worker group is not live")
        os.killpg(pid, signal.SIGKILL)
        print(row["id"])
        sys.exit(0)
    time.sleep(0.05)
raise TimeoutError("No isolated sibling published a checkpoint")
`, String(jobTimeout / 1000), projectId, first.job_id, sibling.job_id, attempt.job_id);
    const interrupted = (await jobs()).find((job) => job.job_id === interruptedId);
    if (!interrupted) throw new Error('The interrupted sibling disappeared from Jobs');
    await expect(secondAttempt(interrupted.job_id).getByRole('button', { name: studioName('resume'), exact: true })).toBeEnabled();
    await second.reload();
    await mapStep(second, 'train').click();
    await second.getByRole('tab', { name: studioName('runs'), exact: true }).click();
    await expect(row(second, sibling).getByText(studioRunStatus('stopped'), { exact: true })).toBeVisible();
    await expect(row(second, interrupted).getByText(studioRunStatus('interrupted'), { exact: true })).toBeVisible();
    await second.getByRole('button', { name: /^Activity( \d+)?$/ }).click();
    await expect(secondAttempt(interrupted.job_id).getByRole('button', { name: studioName('resume'), exact: true })).toBeEnabled();
    await expect.poll(async () => {
      const current = await jobs();
      return current.find((job) => job.job_id === attempt.job_id)?.progress?.completed ?? 0;
    }, { timeout: jobTimeout }).toBeGreaterThan(stopped!.progress!.completed);
    await expect(row(second, first).getByRole('progressbar')).toHaveAttribute('value', /[1-9]/);
    const after = await jobs();
    expect(after.find((job) => job.job_id === first.job_id)?.outcome).toEqual(stopped?.outcome);
    expect(after).toHaveLength(rates.length + 1);
  } finally {
    await second.close();
    await observer.close();
  }
});

test('opens a ninth project window while one stream serves active projects', { tag: '@jobs' }, async ({
  context, page, request, baseURL,
}) => {
  if (!baseURL) throw new Error('The real Studio origin is required');
  const files = await fixture('ordinary-files', '12000');
  const projects = await Promise.all(Array.from({ length: 4 }, async () =>
    (await seedManagedProject(request, files)).snapshot.project_id,
  ));
  const runningProjects = projects.slice(0, 3);
  const observer = await observeJobStreams(baseURL);
  const windows: Page[] = [page];
  const open = async (window: Page, projectId: string) => {
    await window.goto(observer.origin + '/?project=' + projectId);
    await mapStep(window, 'train').click();
    await window.getByRole('tab', { name: studioName('runs'), exact: true }).click();
  };
  const openWindow = async (name: string) => {
    const window = await context.newPage();
    windows.push(window);
    await open(window, name);
    return window;
  };
  const subscriptions = () => observer.subscriptions().map((stream) => [...stream.projects].sort());
  try {
    const owners = await Promise.all(runningProjects.map((project, index) =>
      index === 0 ? open(page, project).then(() => page) : openWindow(project),
    ));
    await Promise.all(owners.map(async (window, index) => {
      const submitted = post(window, '/api/projects/' + runningProjects[index] + '/train-runs');
      await window.getByRole('button', { name: studioName('run'), exact: true }).click();
      const response = await submitted;
      expect(response.status(), await response.text()).toBe(202);
      const { items } = await response.json() as StudioJobSubmission;
      expect(items.map((item) => item.disposition)).toEqual(['admitted']);
    }));
    await Promise.all(Array.from({ length: 5 }, (_, index) =>
      openWindow(runningProjects[index % runningProjects.length]),
    ));
    await expect.poll(subscriptions).toEqual([[...runningProjects].sort()]);
    await Promise.all(windows.map((window) =>
      expect(window.getByRole('table', { name: studioName('runs'), exact: true }).getByRole('progressbar')).toHaveAttribute('value', /[1-9]/, { timeout: jobTimeout }),
    ));
    expect(windows).toHaveLength(8);

    const opening = performance.now();
    const ninth = await openWindow(projects[3]);
    console.log(`Ninth project window opened in ${Math.round(performance.now() - opening)} ms`);
    await expect.poll(subscriptions).toEqual([[...projects].sort()]);
    await ninth.getByRole('button', { name: /^Activity( \d+)?$/ }).click();
    const activity = ninth.getByRole('region', { name: studioName('activity'), exact: true });
    for (const project of runningProjects) {
      const run = activity.getByRole('listitem').filter({ hasText: project });
      await expect(run.getByRole('button', { name: studioName('stop'), exact: true })).toBeEnabled();
    }
  } finally {
    await Promise.all(windows.map((window) => window.close()));
    await observer.close();
  }
});

test('alerts once in the bottom bar while the event stream is refused and catches up when it returns', { tag: '@slow' }, async ({ page, request, baseURL }) => {
  if (!baseURL) throw new Error('The real Studio origin is required');
  const { snapshot, projectPath } = await seedManagedProject(request, await fixture('ordinary-files', '2'));
  const observer = await observeJobStreams(baseURL);
  const bar = page.locator('[data-studio-focus-region="bottom"]');
  const card = page.locator('[data-map-step="train"]');
  try {
    await page.goto(observer.origin + '/?project=' + snapshot.project_id);
    await mapStep(page, 'train').click();
    await expect(card.locator('[data-status-mark="not_run"]')).toBeVisible();
    await expect(page.getByRole('combobox', { name: studioName('machine') })).toBeEnabled();
    await expect(bar.getByRole('alert')).toHaveCount(0);
    await expect(bar.getByRole('status')).toHaveCount(0);
    observer.blockStreams(true);
    await expect(page.getByRole('combobox', { name: studioName('machine') })).toBeDisabled({ timeout: jobTimeout });
    const admission = await request.post(`${projectPath}/train-runs`, { data: {
      token: 'stream-refused', revision: snapshot.revision,
      run_keys: [{ variant: 'default', step: 'train', row: 'default' }],
    } });
    expect(admission.status(), await admission.text()).toBe(202);
    await expect.poll(async () => (await projectJobs(request, snapshot.project_id)).map(({ status }) => status),
      { timeout: jobTimeout }).toEqual(['succeeded']);
    await expect(card.locator('[data-status-mark="succeeded"]')).toHaveCount(0);
    await expect(bar.getByRole('alert')).toHaveCount(1);
    await expect(bar.getByRole('status')).toHaveCount(0);
    observer.blockStreams(false);
    await bar.getByRole('alert').getByRole('button').click();
    await expect(card.locator('[data-status-mark="succeeded"]')).toBeVisible({ timeout: jobTimeout });
    await expect(bar.getByRole('alert')).toHaveCount(0);
    await expect(page.getByRole('combobox', { name: studioName('machine') })).toBeEnabled();
  } finally {
    await observer.close();
  }
});

test('one window holds the event stream for all and hands it on when it closes', { tag: '@slow' }, async ({ context, page, request, baseURL }) => {
  if (!baseURL) throw new Error('The real Studio origin is required');
  await context.addInitScript(() => {
    const counted = window as Window & { sharedWorkersStarted?: number };
    counted.sharedWorkersStarted = 0;
    window.SharedWorker = class extends window.SharedWorker {
      constructor(...args: ConstructorParameters<typeof SharedWorker>) {
        super(...args);
        counted.sharedWorkersStarted! += 1;
      }
    };
  });
  const { snapshot, projectPath } = await seedManagedProject(request, await fixture('ordinary-files', '2'));
  const observer = await observeJobStreams(baseURL);
  const second = await context.newPage();
  const bar = (window: Page) => window.locator('[data-studio-focus-region="bottom"]');
  const open = async (window: Page) => {
    await window.goto(observer.origin + '/?project=' + snapshot.project_id);
    await mapStep(window, 'train').click();
    await expect(window.getByRole('button', { name: studioName('run'), exact: true })).toBeEnabled();
  };
  try {
    await open(page);
    await open(second);
    await expect.poll(() => observer.subscriptions().length).toBe(1);
    for (const window of [page, second]) await expect(bar(window).getByRole('status')).toHaveCount(0);

    await page.close();
    await expect.poll(() => observer.subscriptions().length, { timeout: jobTimeout }).toBe(1);
    await expect(second.getByRole('button', { name: studioName('run'), exact: true })).toBeEnabled({ timeout: jobTimeout });
    await expect(bar(second).getByRole('status')).toHaveCount(0);
    const admission = await request.post(`${projectPath}/train-runs`, { data: {
      token: 'after-handover', revision: snapshot.revision,
      run_keys: [{ variant: 'default', step: 'train', row: 'default' }],
    } });
    expect(admission.status(), await admission.text()).toBe(202);
    await expect(second.locator('[data-map-step="train"] [data-status-mark="succeeded"]')).toBeVisible({ timeout: jobTimeout });
    expect(await second.evaluate(() => (window as Window & { sharedWorkersStarted?: number }).sharedWorkersStarted)).toBe(0);
  } finally {
    await second.close();
    await observer.close();
  }
});

test('names an unreadable run only in its own project window', { tag: '@slow' }, async ({
  context, page, request, baseURL, studio,
}) => {
  if (!baseURL) throw new Error('The real Studio origin is required');
  const files = await fixture('ordinary-files', '12000');
  const [unreadable, readable] = await Promise.all([0, 1].map(async () =>
    (await seedManagedProject(request, files)).snapshot.project_id,
  ));
  const second = await context.newPage();
  const windows = [page, second];
  const open = async (window: Page, projectId: string) => {
    await window.goto(baseURL + '/?project=' + projectId);
    await mapStep(window, 'train').click();
    await window.getByRole('tab', { name: studioName('runs'), exact: true }).click();
    await window.getByRole('button', { name: /^Activity( \d+)?$/ }).click();
  };
  const alert = (window: Page) => window.getByRole('region', { name: studioName('activity'), exact: true })
    .getByRole('alert').filter({ hasText: 'Malformed result is unreadable' });
  try {
    await Promise.all([open(page, unreadable), open(second, readable)]);
    await hostCommand(studio.home, `
from feedbax.host import AdmissionItem, Job, Launch
data = {"run_key": "malformed", "stage_id": "train", "scenario_id": "default", "label": "Malformed result", "coordinates": {}}
job = Job("malformed-result", sys.argv[2], {"train:malformed": "kept"}, Launch((sys.executable, "-c", "pass")), data=data)
host.admit("malformed-result", [AdmissionItem(job.id, job)], record={})
`, unreadable);
    await expect(alert(page)).toBeVisible({ timeout: jobTimeout });
    await page.reload();
    await page.getByRole('button', { name: /^Activity( \d+)?$/ }).click();
    await expect(alert(page)).toBeVisible();

    await Promise.all(windows.map(async (window, index) => {
      const submitted = post(window, '/api/projects/' + [unreadable, readable][index] + '/train-runs');
      await window.getByRole('button', { name: studioName('run'), exact: true }).click();
      expect((await submitted).status()).toBe(202);
    }));
    for (const window of windows) {
      await expect(window.getByRole('table', { name: studioName('runs'), exact: true }).getByRole('progressbar'))
        .toHaveAttribute('value', /[1-9]/, { timeout: jobTimeout });
      await expect(window.getByRole('region', { name: studioName('activity'), exact: true })
        .getByRole('list', { name: studioName('runs'), exact: true }).getByRole('button', { name: studioName('stop'), exact: true }).first())
        .toBeEnabled();
    }
    await expect(alert(page)).toBeVisible();
    await expect(alert(second)).toHaveCount(0);
  } finally {
    await second.close();
  }
});
