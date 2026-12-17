import { expect, type APIRequestContext, type Page } from '@playwright/test';
import type {
  StudioProjectMembers, StudioProjectSnapshot, StudioSavedTrainKey, } from '../../../src/generated/studioContracts';
import { mapStep } from './canonicalTrain';
import { applyTo } from './controls';
import { openView } from './page';
import { activate, activateMenuItem, chooseStepKind, createdFiles, number } from './studioKeyboard';
import { trainPlan } from './stored';
import { studioName } from '../../../src/components/activity/studioVocabulary';

/** Create a shared Evaluate from the current Train selection and author its numeric condition axis. */
export async function authorEvaluateConditions({
  page, request, projectPath, train, selectComponent, field, conditions,
}: {
  page: Page;
  request: APIRequestContext;
  projectPath: string;
  train: StudioSavedTrainKey;
  selectComponent: () => Promise<void>;
  field: string;
  conditions: readonly number[];
}) {
  const initial = await request.post(projectPath + '/op/readProject', { data: {} });
  expect(initial.ok(), await initial.text()).toBe(true);
  const { revision } = await initial.json() as StudioProjectSnapshot;
  const plan = async (revision: string) => {
    return await trainPlan(request, projectPath, revision);
  };
  const upstream = (await plan(revision)).rows.find(({ key }) =>
    key.variant === train.variant && key.step === train.step && key.row === train.row);
  expect(upstream?.result?.receipt.manifest_sha256).toMatch(/^[a-f0-9]{64}$/);

  const created = page.waitForResponse((response) => response.request().method() === 'POST' &&
    new URL(response.url()).pathname === projectPath + '/op/createProjectFiles' &&
    createdFiles(response.request()).some((file) => file.kind === 'step' && file.step.kind === 'evaluate'));
  const card = page.locator(`[data-map-step="${train.step}"]:visible`).first();
  await activate(page, card.locator('button[data-command-id="newStep"]'));
  await chooseStepKind(page, 'Evaluate', true);
  const creation = await created;
  expect(creation.status(), await creation.text()).toBe(201);
  const stepId = createdFiles(creation.request()).find(({ kind }) => kind === 'step')!.id;
  const { revision: authoredStep } = await creation.json() as StudioProjectMembers;
  const initialRows = (await plan(authoredStep)).window_map!;
  expect(initialRows.edges.filter(({ to_key }) => to_key.step === stepId && to_key.variant === train.variant)
    .map(({ from_key }) => from_key)).toEqual([train]);

  await expect(mapStep(page, stepId)).toHaveAttribute('aria-pressed', 'true');
  await openView(page, 'model');
  await selectComponent();
  const inspector = page.getByRole('complementary', { name: studioName('windowInspector'), exact: true });
  const control = inspector.getByRole('region', { name: field + ' field', exact: true });
  const value = control.getByRole('textbox', { name: field, exact: true });
  const edit = async (gesture: () => Promise<void>) => {
    const saved = page.waitForResponse((response) => response.request().method() === 'PATCH' &&
      new URL(response.url()).pathname === projectPath);
    await gesture();
    const response = await saved;
    expect(response.ok(), await response.text()).toBe(true);
    return await response.json() as StudioProjectSnapshot;
  };

  await expect(value).toBeEditable();
  await activate(page, control.getByRole('button', { name: field + ' kind: Value', exact: true }));
  await activateMenuItem(page, page.getByRole('menuitemradio', { name: studioName('sweep'), exact: true }));
  await expect(control.getByRole('button', { name: field + ' kind: Sweep', exact: true })).toBeVisible();
  await expect(value).toBeEditable();
  // The project's other variant reads this Evaluate too, so the sweep's reach is asked at the field.
  const authored = await edit(async () => {
    await number(page, value, conditions.join(', '));
    await activateMenuItem(page, applyTo(page).getByRole('menuitem', { name: 'Whole Step', exact: true }));
  });

  const projection = (await plan(authored.revision)).window_map!;
  const rows = projection.rows.filter(({ key }) => key.step === stepId && key.variant === train.variant);
  expect(rows).toHaveLength(conditions.length);
  expect(projection.edges.filter(({ to_key }) => to_key.step === stepId && to_key.variant === train.variant))
    .toEqual(rows.map(({ key }) => ({ from_key: train, to_key: key })));
  return { stepId, authored, revision: authored.revision, rows };
}
