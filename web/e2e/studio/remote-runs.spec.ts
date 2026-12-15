import type { Request } from '@playwright/test';
import { expect, test, jobTimeout } from './fixtures/studio';
import { readdir, unlink, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import type {
  StudioActivityJob, StudioJobSnapshot, StudioMachineApprovalReceipt, StudioRunEvents,
} from '../../src/generated/studioContracts';
import { fixture, mapStep, runName, shownRunLabel, runProjectFixture, seedManagedProject } from './fixtures/canonicalTrain';
import { pick, popupListbox } from './fixtures/controls';
import { metricPlot } from './fixtures/metricPlot';
import { trainPlan } from './fixtures/stored';
import { studioName, studioRunStatus } from '../../src/components/activity/studioVocabulary';
import { runsTable } from './fixtures/page';

test.use({ studioBackend: 'remote' });
// Every test here needs a Studio of its own kind, which is why each is tagged @jobs; they share one worker.
test.describe.configure({ mode: 'default' });

test('Machine approval reviews the saved selection and collects the remote result', { tag: '@jobs' }, async ({ page, request, studio }, info) => {
  const fixtureRoot = join(studio.home, 'state', 'studio-e2e-remote');
  const { snapshot, projectPath } = await seedManagedProject(request, await fixture('ordinary-files', '2'));
  const path = `${projectPath}/train-runs`;
  const key = { variant: 'default', step: 'train', row: 'default' };
  const attempts = async () => {
    const plan = await trainPlan(request, projectPath, snapshot.revision);
    return plan.rows.find(({ key: row }) => row.step === key.step)!.attempts;
  };

  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await mapStep(page, 'train').click();
  const machine = page.getByRole('combobox', { name: studioName('machine') });
  await expect(machine).toHaveText(studioName('thisMac'));
  await expect(machine.getByRole('img')).toHaveCount(0);
  await machine.click();
  await expect(popupListbox(page).getByRole('option')).toHaveText(['This Mac', 'Rehearsal Machine']);
  await page.keyboard.press('Escape');
  await pick(machine, 'Rehearsal Machine');
  const run = page.getByRole('button', { name: studioName('run'), exact: true });
  await run.click();
  const approval = page.getByRole('dialog', { name: studioRunStatus('awaiting_authorization') });
  await expect(approval.getByText(studioName('costCeiling'), { exact: true })).toBeVisible();
  await expect(approval.getByText('$0.12', { exact: true })).toBeVisible();
  await expect(approval.getByText(studioName('expiry'), { exact: true })).toBeVisible();
  await expect(approval.getByText(studioName('undownloadedResultsDestroyed'), { exact: true })).toBeVisible();
  expect(await attempts()).toEqual([]);
  const activity = await request.get('/api/jobs');
  expect((await activity.json() as StudioJobSnapshot).jobs).toEqual([]);
  expect(await readdir(join(fixtureRoot, 'venues'))).toEqual([]);

  const direct = await request.post(path, { data: {
    revision: snapshot.revision, run_keys: [key], target: 'rehearsal', token: 'unapproved',
  } });
  expect(direct.status()).toBe(409);
  await approval.getByRole('button', { name: studioName('cancel') }).click();
  await expect(approval).toBeHidden();
  expect(await attempts()).toEqual([]);
  expect(await readdir(join(fixtureRoot, 'venues'))).toEqual([]);

  const downloadGate = join(fixtureRoot, 'download-gate');
  const queueGate = join(fixtureRoot, 'queue-gate');
  const openingGate = join(fixtureRoot, 'opening-gate');
  const meter = join(fixtureRoot, 'meter');
  await run.click();
  await Promise.all([writeFile(downloadGate, ''), writeFile(queueGate, ''), writeFile(openingGate, ''), writeFile(meter, '12345')]);
  const accepted = page.waitForResponse((response) => new URL(response.url()).pathname === `${path}/approve`);
  const runs = runsTable(page);
  let approvalReceipt: StudioMachineApprovalReceipt;
  try {
    try {
      try {
        await approval.getByRole('button', { name: studioName('approve') }).click();
        const response = await accepted;
        expect(response.status(), await response.text()).toBe(202);
        approvalReceipt = await response.json() as StudioMachineApprovalReceipt;
        expect(approvalReceipt).toEqual({ session_id: expect.any(String) });
        await expect(approval).toBeHidden();
        await expect(runs.getByText(studioRunStatus('queued'), { exact: true })).toBeVisible();
        await expect(machine.getByRole('img', { name: studioRunStatus('queued'), exact: true })).toBeVisible();
        expect(await readdir(join(fixtureRoot, 'venues'))).toEqual([]);
      } finally {
        await unlink(queueGate);
      }
      await expect(runs.getByRole('cell', { name: studioRunStatus('starting'), exact: true }))
        .toHaveAccessibleDescription('Opening machine: starting the worker service');
      const opening = machine.getByRole('img', { name: 'Opening', exact: true });
      await expect(machine).toHaveText('Rehearsal Machine');
      await expect(opening).toHaveAttribute('data-app-tip', 'Opening · Starting the worker service');
      await machine.click();
      await expect(popupListbox(page).getByRole('option', { name: 'Rehearsal Machine Opening', exact: true })
        .getByRole('img', { name: 'Opening', exact: true })).toBeVisible();
      await page.keyboard.press('Escape');
      const spin = () => opening.locator('svg').evaluate((svg) => getComputedStyle(svg).animationName);
      expect(await spin()).not.toBe('none');
      await page.emulateMedia({ reducedMotion: 'reduce' });
      expect(await spin()).toBe('none');
      await page.emulateMedia({ reducedMotion: null });
      expect(await attempts()).toEqual([]);
    } finally {
      await unlink(openingGate);
    }
    await expect(runs.getByText(studioRunStatus('collecting'), { exact: true })).toBeVisible({ timeout: jobTimeout });
    const meter = runs.getByRole('progressbar', { name: studioRunStatus('collecting') });
    await expect.poll(async () => Number(await meter.getAttribute('max'))).toBeGreaterThan(0);
    expect(Number(await meter.getAttribute('value'))).toBeLessThan(Number(await meter.getAttribute('max')));
    const live = await request.get('/api/jobs', { params: { project: snapshot.project_id, machines: true } });
    expect((await live.json() as StudioJobSnapshot).jobs).toEqual([
      expect.objectContaining({ target: expect.objectContaining({ kind: 'session', session_id: approvalReceipt.session_id }) }),
    ]);
  } finally {
    await unlink(downloadGate);
  }
  await expect(runs.getByText(studioRunStatus('succeeded'), { exact: true })).toBeVisible({ timeout: jobTimeout });
  const [attempt] = await attempts();
  expect(attempt).toMatchObject({ status: 'succeeded', successful_receipt: expect.any(Object) });
  await page.reload();
  await mapStep(page, 'train').click();
  await expect(runs.getByText(studioRunStatus('succeeded'), { exact: true })).toBeVisible();
  await page.getByRole('button', { name: /^Activity( \d+)?$/ }).click();
  const card = page.getByRole('region', { name: 'Rehearsal Machine', exact: true });
  await expect(card.getByText(studioName('closesAt'), { exact: true })).toBeVisible();
  await expect(card.getByText(studioName('billedCost'), { exact: true })).toBeVisible();
  await expect(card.getByText('$0.012345', { exact: true })).toBeVisible();
  await expect(card.getByText(studioName('idleSince'), { exact: true })).toBeVisible();
  await card.getByText(studioName('openingHistory'), { exact: true }).click();
  await expect(card.getByRole('listitem')).toHaveText([
    /Waiting for a machine/, /Connecting to the machine/, /Starting the worker service/,
  ]);
  const close = card.getByRole('button', { name: studioName('close'), exact: true });
  await expect(close).toBeEnabled();
  const closed = page.waitForResponse((response) => new URL(response.url()).pathname ===
    `/api/sessions/${approvalReceipt.session_id}/close`);
  await close.click();
  const confirmation = await closed;
  expect(confirmation.status(), confirmation.statusText()).toBe(204);
  await expect(card).toBeHidden({ timeout: jobTimeout });
  await unlink(meter);
  expect(await attempts()).toEqual([attempt]);
  const retained = await request.get(`/api/jobs/${attempt.job_id}/events`);
  expect(retained.ok(), await retained.text()).toBe(true);
  const { events } = await retained.json() as StudioRunEvents;
  expect(events.map(({ cursor }) => cursor)).toEqual([...new Set(events.map(({ cursor }) => cursor))].sort((a, b) => a - b));
  expect(events.some(({ kind, data }) => kind === 'terminal' && data.outcome === 'succeeded')).toBe(true);
  expect(events.every(({ job_id, venue }) => job_id === attempt.job_id && venue?.session_id === approvalReceipt.session_id))
    .toBe(true);
  // Caught: a window that shows the run of a closed machine reads the machines. Activity, which reads them, is left behind.
  await page.goto('about:blank');
  const machineReads: string[] = [];
  page.on('request', (sent) => { if (new URL(sent.url()).searchParams.get('machines') === 'true') machineReads.push(sent.url()); });
  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await mapStep(page, 'train').click();
  await runs.getByRole('rowheader', { name: runName('Train') }).getByRole('button').click();
  await page.getByRole('button', { name: studioName('openRun'), exact: true }).click();
  await expect(metricPlot(page, 'train_loss').getByRole('img').locator(`path[data-attempt="${attempt.job_id}"]`).first())
    .toBeAttached();
  expect(machineReads).toEqual([]);
});

test('A set of six remote rows keeps its Jobs states and commands across reloads', { tag: '@jobs' }, async ({ page, request, studio }, info) => {
  const { snapshot, projectPath } = await seedManagedProject(request, await fixture(
    'ordinary-files', '20000', '0.001', '0.0011', '0.0012', '0.0013', '0.0014', '0.0015',
  ));
  const path = `${projectPath}/train-runs`;
  const runs = runsTable(page);
  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await mapStep(page, 'train').click();
  await expect(runs.getByText(studioRunStatus('not_run'), { exact: true })).toHaveCount(6);
  const rows = (await trainPlan(request, projectPath, snapshot.revision)).rows;
  expect(rows).toHaveLength(6);
  const jobs = async () => {
    const response = await request.get('/api/jobs', { params: { project: snapshot.project_id, machines: true } });
    expect(response.ok(), await response.text()).toBe(true);
    return (await response.json() as StudioJobSnapshot).jobs;
  };
  const job = async (id: string) => (await jobs()).find(({ job_id }) => job_id === id);
  const rowName = (activity: StudioActivityJob) => shownRunLabel(rows.find(({ key }) =>
    JSON.stringify([key.variant, key.step, key.row]) === activity.run_key)!);
  const row = (activity: StudioActivityJob) => runs.getByRole('row').filter({
    has: page.getByRole('rowheader', { name: runName(rowName(activity)) }),
  });
  const reopen = async () => {
    await page.reload();
    await mapStep(page, 'train').click();
  };
  const command = (name: string) => page.getByRole('button', { name, exact: true });

  await pick(page.getByRole('combobox', { name: studioName('machine') }), /^Rehearsal Machine/);
  await command('Run').click();
  const approval = page.getByRole('dialog', { name: studioRunStatus('awaiting_authorization') });
  await expect(approval.getByRole('listitem')).toHaveCount(6);
  await expect(approval.getByText(studioName('costCeiling'), { exact: true })).toBeVisible();
  expect(await jobs()).toEqual([]);
  const accepted = page.waitForResponse((response) => new URL(response.url()).pathname === `${path}/approve`);
  await approval.getByRole('button', { name: studioName('approve') }).click();
  const response = await accepted;
  expect(response.status(), await response.text()).toBe(202);
  const { session_id: session } = await response.json() as StudioMachineApprovalReceipt;
  const queued = runs.getByRole('cell', { name: studioRunStatus('queued'), exact: true });
  await expect(queued).toHaveCount(2, { timeout: jobTimeout });
  for (const cell of await queued.all()) await expect(cell).toHaveAccessibleDescription('Waiting for a training slot.');
  await expect.poll(async () => (await jobs()).filter(({ status }) => status === 'running').length,
    { timeout: jobTimeout }).toBe(4);
  expect((await jobs()).map(({ target }) => target)).toEqual(Array.from({ length: 6 }, () =>
    expect.objectContaining({ kind: 'session', session_id: session })));
  // Caught: a step with live runs on a machine, none of them open, reads the machines.
  const machineReads: string[] = [];
  const countMachineRead = (sent: Request) => {
    if (new URL(sent.url()).searchParams.get('machines') === 'true') machineReads.push(sent.url());
  };
  page.on('request', countMachineRead);
  await reopen();
  await expect(runs.getByText(studioRunStatus('queued'), { exact: true })).toHaveCount(2);
  await expect(runs.getByText(studioRunStatus('running'), { exact: true })).toHaveCount(4);
  expect(machineReads).toEqual([]);
  page.off('request', countMachineRead);
  let active = (await jobs()).filter(({ status }) => status === 'running');
  expect(active.every(({ target }) => target?.kind === 'session' && target.session_id === session)).toBe(true);
  const checkpoint = active[0];
  const force = active[1];
  const interrupt = active[2];

  await row(checkpoint).getByRole('button').click();
  const stop = page.waitForResponse((result) => new URL(result.url()).pathname === '/api/jobs/stop');
  await command('Stop').click();
  expect((await stop).status()).toBe(202);
  await expect(row(checkpoint).getByText(studioRunStatus('stopped'), { exact: true })).toBeVisible({ timeout: jobTimeout });
  await reopen();
  await row(checkpoint).getByRole('button').click();
  await expect(row(checkpoint).getByText(studioRunStatus('stopped'), { exact: true })).toBeVisible();
  expect(await job(checkpoint.job_id)).toMatchObject({ status: 'stopped', can_resume: true });
  const continuation = page.waitForResponse((result) =>
    new URL(result.url()).pathname === `/api/projects/${checkpoint.project_id}/jobs/${checkpoint.job_id}/resume`);
  await command('Resume').click();
  const continued = await continuation;
  expect(continued.status(), await continued.text()).toBe(202);
  expect(await continued.json()).toMatchObject({ continues: checkpoint.job_id, target: { kind: 'session', session_id: session } });

  await row(force).getByRole('button').click();
  const forced = page.waitForResponse((result) => new URL(result.url()).pathname === '/api/jobs/stop');
  await command('Force Stop').click();
  expect((await forced).status()).toBe(202);
  await expect.poll(async () => (await job(force.job_id))?.status).not.toMatch(/^(queued|running|stopping|starting)$/);
  await reopen();
  expect(await job(force.job_id)).toMatchObject({ status: expect.stringMatching(/^(stopped|interrupted)$/) });

  await runProjectFixture('web.e2e.studio.fixtures.remote_run_process', studio.home, session, interrupt.job_id);
  await expect(row(interrupt).getByText(studioRunStatus('interrupted'), { exact: true })).toBeVisible({ timeout: jobTimeout });
  await reopen();
  await row(interrupt).getByRole('button').click();
  await expect(row(interrupt).getByText(studioRunStatus('interrupted'), { exact: true })).toBeVisible();
  await expect(command('Resume')).toBeEnabled();
  expect(await job(interrupt.job_id)).toMatchObject({ status: 'interrupted', can_resume: true });

  active = (await jobs()).filter(({ status }) => /^(queued|running|starting|stopping)$/.test(status));
  if (active.length) {
    const stopped = await request.post('/api/jobs/stop', { data: { job_ids: active.map(({ job_id }) => job_id), mode: 'force' } });
    expect(stopped.status(), await stopped.text()).toBe(202);
    expect(await stopped.json()).toEqual(active.map(({ job_id }) => expect.objectContaining({ job_id, error: null })));
  }
  await expect.poll(async () => {
    const response = await request.get('/api/sessions');
    const machines = await response.json() as StudioJobSnapshot['sessions'];
    return machines.find((machine) => machine.id === session && 'can_close' in machine);
  }, { timeout: jobTimeout }).toMatchObject({ can_close: true });
  const closed = await request.post(`/api/sessions/${session}/close`);
  expect(closed.status(), closed.statusText()).toBe(204);
});

test('Opening refusal survives reload on the exact approved row', { tag: '@slow' }, async ({ page, request, studio }, info) => {
  const refusal = join(studio.home, 'state', 'studio-e2e-remote', 'opening-refusal');
  const { snapshot, projectPath } = await seedManagedProject(request, await fixture('ordinary-files', '2'));
  const path = `${projectPath}/train-runs`;
  const runs = runsTable(page);
  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await mapStep(page, 'train').click();
  await pick(page.getByRole('combobox', { name: studioName('machine') }), /^Rehearsal Machine/);
  await page.getByRole('button', { name: studioName('run'), exact: true }).click();
  const approval = page.getByRole('dialog', { name: studioRunStatus('awaiting_authorization') });
  await writeFile(refusal, '');
  try {
    const ack = page.waitForResponse((response) => new URL(response.url()).pathname === `${path}/approve`);
    await approval.getByRole('button', { name: studioName('approve') }).click();
    const accepted = await ack;
    expect(accepted.status(), await accepted.text()).toBe(202);
    await expect(approval).toBeHidden();
    await expect(runs.getByText(studioRunStatus('failed'), { exact: true })).toBeVisible({ timeout: jobTimeout });
    await page.reload();
    await mapStep(page, 'train').click();
    await expect(runs.getByText(studioRunStatus('failed'), { exact: true })).toBeVisible();
    await expect(runs.getByRole('cell', { name: /^Failed\b/ }))
      .toContainText('Starting the worker service · The worker service could not be started.');
    const projected = await trainPlan(request, projectPath, snapshot.revision);
    expect(projected.rows).toEqual([expect.objectContaining({ status: 'failed', attempts: [] })]);
    const replay = await request.post(`${path}/approve`, { data: accepted.request().postDataJSON() });
    expect(replay.status(), await replay.text()).toBe(202);
    expect(await replay.json()).toEqual(await accepted.json());

    // Dismiss is on the failed run's menu and, with the run selected, in the palette; it takes the failure off the run.
    const mark = page.locator('[data-map-step="train"] [data-result-run]').first();
    await mark.click();
    await mark.click({ button: 'right' });
    await expect(page.getByRole('menu').getByRole('menuitem', { name: studioName('dismiss') })).toBeVisible();
    await page.keyboard.press('Escape');
    await page.getByRole('button', { name: studioName('commandPalette'), exact: true }).click();
    const dismissed = page.waitForResponse((response) => new URL(response.url()).pathname === `${projectPath}/runs/dismiss`);
    await page.getByRole('dialog', { name: studioName('commandPalette') })
      .getByRole('option', { name: new RegExp(`^${studioName('dismiss')}\\b`) }).click();
    expect((await dismissed).status()).toBe(204);
    await expect(runs.getByText(studioRunStatus('failed'), { exact: true })).toBeHidden();
    expect((await trainPlan(request, projectPath, snapshot.revision)).rows)
      .toEqual([expect.objectContaining({ attempts: [] })]);
    expect((await trainPlan(request, projectPath, snapshot.revision)).rows[0].status).not.toBe('failed');
  } finally {
    await unlink(refusal);
  }
});

test('The Machine picker follows provider failure and recovery without reload', { tag: '@slow' }, async ({ page, request, studio }, info) => {
  const outage = join(studio.home, 'state', 'studio-e2e-remote', 'provider-unreachable');
  const { snapshot } = await seedManagedProject(request, await fixture('ordinary-files', '2'));
  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await mapStep(page, 'train').click();
  const machine = page.getByRole('combobox', { name: studioName('machine') });
  const run = page.getByRole('button', { name: studioName('run'), exact: true });
  await pick(machine, 'Rehearsal Machine');
  await writeFile(outage, '');
  try {
    await run.click();
    await expect(machine).toHaveText('Rehearsal Machine');
    await expect(machine.getByRole('img', { name: 'Unreachable', exact: true }))
      .toHaveAttribute('data-app-tip', 'Unreachable · The provider did not answer.');
    await expect(machine).toHaveAccessibleDescription('Unreachable · The provider did not answer.');
    await expect(run).toBeDisabled();
  } finally {
    await unlink(outage);
  }
  await expect(machine.getByRole('img')).toHaveCount(0, { timeout: jobTimeout });
  await expect(run).toBeEnabled();
});
