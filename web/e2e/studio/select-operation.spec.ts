import { expect, test } from './fixtures/studio';
import { type Locator } from '@playwright/test';
import {
  analysisDocumentSchemaId, type OperationElement, type StudioAnalyzeAuthoring, type StudioProjectDocument,
} from '../../src/generated/studioContracts';
import { enter, mapStep, runProjectFixture } from './fixtures/canonicalTrain';
import { pick, popupListbox, reveal } from './fixtures/controls';
import { payloadOf } from './fixtures/stored';
import { studioName } from '../../src/components/activity/studioVocabulary';
import { tab, windowInspector } from './fixtures/page';

// Catches a selection that keeps one value of several, a class switch that is refused or cannot be made because its
// coordinate's values are known only at run, a coordinate left from another dimension without its Problem, and a
// coordinate list that does not follow the dimension.
test('a Select is authored by values, range and typed run-time values along the chosen dimension', async ({ page, request, studio }) => {
  const project: string = JSON.parse(await runProjectFixture(
    'web.e2e.studio.fixtures.canonical_evaluate', 'seed-selected-figure', studio.home, 'select-operation',
  ));
  const path = '/api/projects/' + project;
  const read = page.waitForResponse((response) => response.ok()
    && new URL(response.url()).pathname === path + '/op/readAnalyzeAuthoring');
  await page.goto('/?project=' + encodeURIComponent(project));
  await mapStep(page, 'analyze').click();
  await tab(page, 'analysis').click();
  const choices = (await (await read).json() as StudioAnalyzeAuthoring).choices!.select;
  await page.getByRole('tabpanel', { name: studioName('analysis'), exact: true })
    .getByRole('group', { name: 'Select Select', exact: true }).click();
  await reveal(page, 'inspector');
  const inspector = windowInspector(page);
  const control = (name: string) => inspector.getByRole('combobox', { name, exact: true });

  const dimensions = choices.dimension;
  if (dimensions.kind !== 'dimension') throw new Error('Select offers no dimensions');
  const dimension = (value: string) => dimensions.choices.find((choice) => choice.value === value)!.label;
  const byValues = choices['selection.values.coordinate'];
  if (byValues.kind !== 'by_setting') throw new Error('Select values do not follow its dimension');
  const along = (value: string) => {
    const offered = byValues.by_value[value];
    if (offered.kind !== 'coordinate_value') throw new Error('Select offers no values along ' + value);
    return offered.coordinates[0];
  };
  const trials = along('trial').values;
  if (trials.kind !== 'listed') throw new Error('The trials are not listed');

  async function stored(edit: () => Promise<void>) {
    const saved = page.waitForResponse((response) => response.request().method() === 'PATCH'
      && new URL(response.url()).pathname === path);
    await edit();
    const response = await saved;
    expect(response.ok(), await response.text()).toBe(true);
    const { snapshot } = await (await request.post(path + '/op/readProjectOpened', { data: {} })).json() as StudioProjectDocument;
    return (payloadOf(snapshot, 'analysis', analysisDocumentSchemaId).operations!.select as OperationElement).params;
  }
  /** Chooses a class by its place in the schema: Position, Range, Values. */
  async function choose(trigger: Locator, position: number) {
    await trigger.click();
    await popupListbox(page).getByRole('option').nth(position).click();
    await expect(popupListbox(page)).toBeHidden();
  }
  const [position, range, values] = [0, 1, 2];

  expect(await stored(() => choose(control('Selection'), values))).toEqual({
    dimension: 'trial', selection: { kind: 'values', coordinate: 'trial', values: [trials.stated[0].value] },
  });
  expect(await stored(() => pick(control('Add Values'), trials.stated[4].label))).toEqual({
    dimension: 'trial', selection: { kind: 'values', coordinate: 'trial', values: [trials.stated[0].value, trials.stated[4].value] },
  });

  await stored(() => pick(control('Dimension'), dimension('state_time')));
  await expect(control('Field')).toHaveAccessibleDescription(/\S/);
  expect(await stored(() => choose(control('Selection'), range))).toEqual({
    dimension: 'state_time', selection: { kind: 'range', coordinate: 'state_time' },
  });
  await expect(control('Field')).toHaveAccessibleDescription('');

  // Time's values are known only at run, so Values waits for typed ones; the stored class stays until then.
  await stored(() => choose(control('Selection'), position));
  await choose(control('Selection'), values);
  await expect(control('Field')).toHaveText(along('state_time').label);
  expect(await stored(() => enter(inspector.getByRole('textbox', { name: /^Values/ }), '0, 0.2'))).toEqual({
    dimension: 'state_time', selection: { kind: 'values', coordinate: 'state_time', values: [0, 0.2] },
  });
});
