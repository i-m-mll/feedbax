import { expect, test, jobTimeout } from './fixtures/studio';
import type { StudioJobSubmission } from '../../src/generated/studioContracts';
import { mapStep, runProjectFixture } from './fixtures/canonicalTrain';
import { documentKeys, stepKeys, storedStep, trainPlan } from './fixtures/stored';
import { studioName, studioRunStatus } from '../../src/components/activity/studioVocabulary';
import { readSaved, runsTable, tab } from './fixtures/page';

test('a duplicated Train step reads its source\'s results until it differs, and one Undo removes it', { tag: '@jobs' }, async ({ page, request, studio }) => {
  const projectId: string = JSON.parse(await runProjectFixture(
    'web.e2e.studio.fixtures.canonical_evaluate', 'seed-step-rename', studio.home, 'step-duplicate',
  ));
  const projectPath = `/api/projects/${projectId}`;
  const saved = () => readSaved(request, projectPath);
  async function rows() {
    const { revision } = await saved();
    return Object.fromEntries((await trainPlan(request, projectPath, revision)).rows.map((row) => [row.key.step, row]));
  }
  async function command(name: string) {
    await page.getByRole('button', { name: studioName('commandPalette'), exact: true }).click();
    await page.getByRole('dialog', { name: studioName('commandPalette') }).getByRole('option', { name: new RegExp(`^${name}\\b`) }).click();
  }

  await page.goto(`/?project=${encodeURIComponent(projectId)}`);
  await mapStep(page, 'train').click();
  await tab(page, 'runs').click();
  const submitted = page.waitForResponse((response) =>
    response.request().method() === 'POST' && new URL(response.url()).pathname === `${projectPath}/train-runs`);
  await page.getByRole('button', { name: studioName('run'), exact: true }).click();
  const accepted = await submitted;
  expect(accepted.status(), await accepted.text()).toBe(202);
  expect((await accepted.json() as StudioJobSubmission).items.map(({ disposition }) => disposition)).toEqual(['admitted']);
  await expect(runsTable(page).getByText(studioRunStatus('succeeded'), { exact: true })).toBeVisible({ timeout: jobTimeout });
  const before = await saved();

  await command('Duplicate Step fitting / Train');
  await expect.poll(async () => stepKeys(await saved()).sort()).toEqual(['baseline', 'train', 'train-2']);
  const duplicated = await saved();
  expect(storedStep(duplicated, 'train-2')).toEqual({ ...storedStep(before, 'train'), label: 'Train 2' });
  expect(documentKeys(duplicated).sort()).toEqual(documentKeys(before).sort());
  const read = await rows();
  expect(read['train-2'].request_id).toBe(read.train.request_id);
  expect(read['train-2'].status).toBe('succeeded');
  expect(read['train-2'].result).toEqual(read.train.result);
  await expect(mapStep(page, 'train-2')).toHaveAttribute('aria-pressed', 'true');
  await expect(runsTable(page).getByText(studioRunStatus('succeeded'), { exact: true })).toBeVisible();

  await command('Undo');
  await expect.poll(async () => stepKeys(await saved()).sort()).toEqual(['baseline', 'train']);
  const restored = await saved();
  expect(restored.project).toEqual(before.project);
  expect(restored.presentation).toEqual(before.presentation);

  await mapStep(page, 'train').click();
  await command('Duplicate Step fitting / Train');
  await expect.poll(async () => stepKeys(await saved()).sort()).toEqual(['baseline', 'train', 'train-2']);
  const edited = await request.patch(projectPath, { data: {
    revision: (await saved()).revision, address: { kind: 'step', id: 'train-2' },
    patches: [{ op: 'replace', path: '/base/inline/training_config/n_batches', value: 3 }],
  } });
  expect(edited.ok(), await edited.text()).toBe(true);
  const changed = await rows();
  expect(changed.train.status).toBe('succeeded');
  expect(changed['train-2'].request_id).not.toBe(changed.train.request_id);
  expect(changed['train-2'].status).not.toBe('succeeded');
});
