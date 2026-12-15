import { readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import type { CDPSession, Page } from '@playwright/test';
import { expect, test } from './fixtures/studio';
import { runProjectFixture } from './fixtures/canonicalTrain';

type Address = { variant: string; step_id: string };
type Edits = Record<string, readonly [file: string, member: readonly (string | number)[]]>;
type Measured = Record<'counts' | 'wall' | 'page', Record<string, number>>;

/** What the page has read of one revision. */
type Read = { order?: string[]; started: number; compiled: Set<string>; checked: Map<string, number>; replies: number; at: number };
type Profile = {
  revisions: Map<string, Read>; parsing: number; bytes: number; structureRows: number; statusRows: number; mutated: number;
  /** Resolves once the page has drawn the revision after `before` whole: its name and the times it was read and drawn. */
  drawn(before: string | undefined): Promise<{ revision: string; firstReply: number; read: number; drawn: number; mutated: number }>;
};
declare global { interface Window { editProfile: Profile } }

/**
 * Times each parse of a reply or an event in the page, and follows which steps of each revision have arrived. The page
 * reads both through `JSON.parse`, once `Response.json` does too.
 */
function instrument() {
  const id = ({ variant, step_id }: Address) => `${variant}/${step_id}`;
  const revisions = new Map<string, Read>();
  const state: Profile = {
    revisions, parsing: 0, bytes: 0, structureRows: 0, statusRows: 0, mutated: 0,
    drawn: async (before) => {
      const now = () => performance.timeOrigin + performance.now();
      const whole = (read: Read) => read.replies === 2 && !!read.order && read.order.every((step) =>
        read.compiled.has(step) && (read.checked.get(step) ?? -1) >= read.started);
      for (;;) {
        const latest = [...revisions].at(-1);
        if (latest && latest[0] !== before && whole(latest[1])) {
          const [revision, read] = latest;
          // The page is drawn once it has nothing left to run twice in a row, and has then shown a frame.
          for (let turn = 0; turn < 2; turn++) {
            await new Promise((done) => requestIdleCallback(done));
            await new Promise((done) => requestAnimationFrame(done));
          }
          return { revision, firstReply: read.at, read: lastRead, drawn: now(), mutated: state.mutated };
        }
        await new Promise((done) => requestAnimationFrame(done));
      }
    },
  };
  let lastRead = 0;
  window.editProfile = state;
  const parse = JSON.parse;
  const of = (revision: string) => {
    let read = revisions.get(revision);
    if (!read) revisions.set(revision, read = { started: 0, compiled: new Set(), checked: new Map(), replies: 0, at: 0 });
    return read;
  };
  const note = (value: any) => {
    const arrived = performance.timeOrigin + performance.now();
    if (value?.structure?.revision && value.step) {
      of(value.structure.revision).compiled.add(id(value.step));
      state.structureRows += value.structure.window_map.rows.length;
    } else if (value?.runs && value.step && value.check !== undefined) {
      of(value.revision).checked.set(id(value.step), value.check);
      state.statusRows += value.runs.window_map.rows.length;
    } else if (value?.revision && value.order && value.window_map) {
      const read = of(value.revision);
      read.at ||= arrived;
      read.replies += 1;
      read.order = value.order.map(id);
      const pending = new Set((value.pending ?? []).map(id));
      if (value.started_check === undefined) {
        state.structureRows += value.window_map.rows.length;
        for (const step of read.order!) if (!pending.has(step)) read.compiled.add(step);
      } else {
        state.statusRows += value.window_map.rows.length;
        read.started = value.started_check;
      }
    } else return;
    lastRead = arrived;
  };
  JSON.parse = (text: string, reviver?: Parameters<typeof JSON.parse>[1]) => {
    const started = performance.now();
    const value = parse(text, reviver);
    if (text.length > 1000) {
      state.parsing += performance.now() - started;
      state.bytes += text.length;
      note(value);
    }
    return value;
  };
  Response.prototype.json = async function json(this: Response) { return JSON.parse(await this.text()); };
  new MutationObserver(() => { state.mutated = performance.timeOrigin + performance.now(); })
    .observe(document, { subtree: true, childList: true, attributes: true, characterData: true });
}

async function work(session: CDPSession, page: Page) {
  const { metrics } = await session.send('Performance.getMetrics');
  const chrome = new Map(metrics.map(({ name, value }) => [name, value]));
  const { parsing, bytes, structureRows, statusRows } = await page.evaluate(() => {
    const { parsing, bytes, structureRows, statusRows } = window.editProfile;
    return { parsing, bytes, structureRows, statusRows };
  });
  const [script, layout, style, task] = ['ScriptDuration', 'LayoutDuration', 'RecalcStyleDuration', 'TaskDuration'].map((name) => chrome.get(name)!);
  return { parsing: parsing / 1000, script, layout: layout + style, task, bytes, structureRows, statusRows };
}

/** Milliseconds from one edit's last drawing to the next save, as between the edits of a person. */
const pause = 6_000;

/** What writes a new number at an edit's member of its file, as an editor saves it; returns the time it was written. */
async function saver(folder: string, [file, member]: Edits[string]) {
  const path = join(folder, file);
  const content = JSON.parse(await readFile(path, 'utf8'));
  const at = member.slice(0, -1).reduce((value, key) => value[key], content);
  const key = member.at(-1)!;
  const first: number = at[key];
  return async (number: number) => {
    at[key] = first + (Number.isInteger(first) ? number : number / 65536);
    const saved = Date.now();
    await writeFile(path, JSON.stringify(content, null, 2));
    return saved;
  };
}

/**
 * `scripts/edit_profile.py` runs this on a project and its edits and reads `FEEDBAX_EDIT_PROFILE_REPORT`. Without
 * them it times the fixture's. Nothing is compared with a budget: a window that never draws the saved revision fails.
 */
test('times a saved edit from the save to the last row drawn @responsiveness', async ({ page, studio }, info) => {
  test.setTimeout(600_000);
  const { FEEDBAX_EDIT_PROFILE_PROJECT: source, FEEDBAX_EDIT_PROFILE_EDITS: named, FEEDBAX_EDIT_PROFILE_REPORT: report } = process.env;
  const seeded = JSON.parse(source
    ? await runProjectFixture('web.e2e.studio.fixtures.edit_profile', 'copy', studio.home, source)
    : await runProjectFixture('web.e2e.studio.fixtures.edit_profile', 'seed', studio.home, 'edited')) as { project: string; folder: string; edits?: Edits };
  const edits = seeded.edits ?? JSON.parse(await readFile(named!, 'utf8')) as Edits;
  await page.addInitScript(instrument);
  await page.goto(`/?project=${encodeURIComponent(seeded.project)}`);
  const next = (before?: string) => page.evaluate((revision) =>
    window.editProfile.drawn(revision), before);
  let { revision } = await next();
  await expect(page.locator('[data-map-card]').first()).toBeVisible();
  await page.screenshot({ path: info.outputPath('opened.png') });
  const session = await page.context().newCDPSession(page);
  await session.send('Performance.enable');
  const measured: Record<string, Measured[]> = {};
  const saves = await Promise.all(Object.entries(edits).map(async ([name, edit]) => [name, await saver(seeded.folder, edit)] as const));
  for (let round = 1; round <= Number(process.env.FEEDBAX_EDIT_PROFILE_ROUNDS ?? 1); round++) {
    for (const [name, save] of saves) {
      // The backend writes an edit's compiled work to its cache once it has answered; the next edit is not to wait on that.
      await page.waitForTimeout(pause);
      const before = await work(session, page);
      const saved = await save(round);
      const shown = await next(revision);
      const after = await work(session, page);
      ({ revision } = shown);
      const spent = (part: keyof typeof before) => after[part] - before[part];
      (measured[name] ??= []).push({
        counts: {
          'rows received: structure': spent('structureRows'), 'rows received: statuses': spent('statusRows'),
          'MB parsed': spent('bytes') / 1e6,
        },
        wall: {
          'to the first reply read': (shown.firstReply - saved) / 1000,
          'to the last event read': (shown.read - saved) / 1000,
          'to the last change of the page': (shown.mutated - saved) / 1000,
          'to the last row drawn': (shown.drawn - saved) / 1000,
        },
        page: {
          'parsing JSON': spent('parsing'), 'other scripts': spent('script') - spent('parsing'),
          'style and layout': spent('layout'), 'painting and the rest': spent('task') - spent('script') - spent('layout'),
          all: spent('task'),
        },
      });
    }
  }
  await session.detach();
  // An open page's shown names are checked, which reads the trials of every step of the project.
  await page.close();
  await info.attach('edit-profile', { body: JSON.stringify(measured, null, 2), contentType: 'application/json' });
  if (report) await writeFile(report, JSON.stringify(measured));
});
