import { expect, test, jobTimeout } from './fixtures/studio';
import type {
  StudioJobSubmission, StudioProjectDocument, StudioSavedTrainRuns,
} from '../../src/generated/studioContracts';
import { enter, mapStep, runProjectFixture, seedManagedProject } from './fixtures/canonicalTrain';
import { submittedFor } from './fixtures/stored';

test.use({ viewport: { width: 1440, height: 900 } });

test('saves and runs managed optimizer and attachment sweeps', { tag: '@round' }, async ({ page, request, studio }, info) => {
  const { snapshot, projectPath, configuration } = await seedManagedProject(request, []);
  const id = snapshot.project_id;
  const url = '/?project=' + encodeURIComponent(id);
  const runsPath = projectPath + '/train-runs';
  await runProjectFixture('web.e2e.studio.fixtures.stored_model', studio.home, configuration.project, 'managed-fields');
  const save = async () => {
    const response = await request.get(projectPath + '/open');
    expect(response.ok(), await response.text()).toBe(true);
    return ((await response.json()) as StudioProjectDocument).snapshot;
  };
  const plan = async (revision: string) => {
    const response = await request.get(runsPath + '?window_map=true&revision=' + revision);
    expect(response.ok(), await response.text()).toBe(true);
    return await response.json() as StudioSavedTrainRuns;
  };
  await page.goto(url);
  await mapStep(page, 'train').click();
  await page.getByRole('tab', { name: 'Runs', exact: true }).click();
  const training = page.getByRole('complementary', { name: 'Inspector', exact: true });
  const rate = training.getByRole('textbox', { name: 'Learning Rate Value', exact: true });
  await expect(rate).toHaveValue('0.001');
  /** The values the Train's runs take on each of its axes, by axis, as the plan gives them. */
  const swept = async () => {
    const { rows } = (await plan((await save()).revision)).window_map!;
    const values: Record<string, unknown[]> = {};
    for (const { key, coordinates } of rows) {
      if (key.step !== 'train') continue;
      for (const [axis, { value }] of Object.entries(coordinates)) {
        values[axis] ??= [];
        if (!values[axis].includes(value)) values[axis].push(value);
      }
    }
    return values;
  };
  /** Acts, then waits for the project write the action makes, so the next read sees it. */
  const saving = async (action: () => Promise<unknown>) => {
    const written = page.waitForResponse((response) =>
      response.request().method() === 'PATCH' && new URL(response.url()).pathname === projectPath);
    await action();
    const response = await written;
    expect(response.ok(), await response.text()).toBe(true);
  };
  await saving(() => enter(rate, 'geomspace(0.001, 0.004, 2)'));
  expect((await swept())['learning-rate']).toEqual([0.001, 0.004]);

  const model = page.getByRole('tabpanel', { name: 'Model', exact: true });
  const inspector = page.getByRole('complementary', { name: 'Inspector', exact: true });
  await page.getByRole('tab', { name: 'Model', exact: true }).click();
  await model.locator('[data-id="wrapper"] header').dblclick();
  await model.locator('[data-id="controller"] header').dblclick();
  const fieldResponse = (hasEdit: boolean) => page.waitForResponse((response) => {
    if (response.request().method() !== 'POST' || !new URL(response.url()).pathname.endsWith('/model/fields')) return false;
    const body = response.request().postDataJSON();
    return body?.owner?.element?.id === 'training-scale' && body?.run?.step === 'train' && Boolean(body.edit) === hasEdit;
  });
  const projected = fieldResponse(false);
  await model.getByRole('button', { name: 'Attachment Scale', exact: true }).click();
  const ready = await projected;
  expect(ready.ok(), await ready.text()).toBe(true);
  const factor = inspector.getByRole('textbox', { name: 'Factor', exact: true });
  await expect(factor).toHaveValue('1');
  await inspector.getByRole('button', { name: 'Factor kind: Value', exact: true }).click();
  await page.getByRole('menuitemradio', { name: 'Sweep', exact: true }).click();
  const factorEdit = fieldResponse(true);
  await saving(() => enter(factor, 'linspace(0.5, 1, 2)'));
  const prepared = await factorEdit;
  expect(prepared.ok(), await prepared.text()).toBe(true);
  expect((await prepared.json()).problems ?? []).toEqual([]);
  expect(Object.entries(await swept()).filter(([axis]) => axis !== 'learning-rate').map(([, values]) => values))
    .toEqual([[0.5, 1]]);

  const saved = await save();
  const before = await plan(saved.revision);
  expect(before.window_map?.problems).toEqual([]);
  expect(before.rows).toHaveLength(4);
  expect(new Set(before.rows.map(({ request_id }) => request_id)).size).toBe(4);
  await page.reload();
  await mapStep(page, 'train').click();
  await page.getByRole('tab', { name: 'Runs', exact: true }).click();
  await expect(rate).toHaveValue('geomspace(0.001, 0.004, 2)');
  await page.getByRole('tab', { name: 'Model', exact: true }).click();
  // The reloaded window reopens the Model where it was left, inside the controller.
  await expect(model.getByRole('navigation', { name: 'Model Path', exact: true }).getByRole('button'))
    .toHaveText(['', '› Wrapper', '› Controller']);
  await model.getByRole('button', { name: 'Attachment Scale', exact: true }).click();
  await expect(factor).toHaveValue('linspace(0.5, 1, 2)');
  await page.getByRole('tab', { name: 'Runs', exact: true }).click();
  const runs = page.getByRole('tabpanel', { name: 'Runs', exact: true });
  const first = before.rows[0];
  await runs.getByRole('table', { name: 'Runs' }).getByRole('button').first().click();
  const response = page.waitForResponse((response) =>
    response.request().method() === 'POST' && new URL(response.url()).pathname === runsPath);
  await runs.getByRole('button', { name: 'Run', exact: true }).click();
  const admitted = await response;
  expect(admitted.status(), await admitted.text()).toBe(202);
  const items = submittedFor((await admitted.json() as StudioJobSubmission).items, first.key.step);
  expect(items).toEqual([expect.objectContaining({
    run_key: JSON.stringify([first.key.variant, first.key.step, first.key.row]),
    disposition: 'admitted', job_id: expect.any(String),
  })]);
  await expect.poll(async () => (await plan(saved.revision)).rows.find(({ request_id }) =>
    request_id === first.request_id)?.attempts[0]?.status, { timeout: jobTimeout }).toBe('succeeded');
  const completed = (await plan(saved.revision)).rows.find(({ request_id }) => request_id === first.request_id)!;
  expect(completed.attempts).toEqual([expect.objectContaining({
    job_id: items[0].job_id, status: 'succeeded',
    progress: { completed_updates: 2, total_updates: 2 },
    successful_receipt: expect.objectContaining({ manifest_sha256: expect.any(String) }),
  })]);
  console.info('Managed Field execution', JSON.stringify({
    revision: saved.revision, request: completed.request_id, row: completed.key,
    axes: before.window_map?.steps.find(({ step_id }) => step_id === 'train')?.axes, attempt: completed.attempts[0],
  }));
});
