/**
 * The window of `scripts/window_reads.py`: opens a project of a running Studio, waits for its last request, opens it
 * again with every group of the map expanded, opens each step in turn, and closes. It says `ready` once its browser runs, reads `{origin, ticket, pace}` as one line of stdin,
 * and prints one line of JSON: when each part began, at epoch seconds, and every request the page made.
 */
import { chromium, type Page } from '@playwright/test';
import { createInterface } from 'node:readline';
import { followRequests, openStep } from '../e2e/studio/fixtures/openedSteps';
import { readPaths } from '../src/generated/studioContracts';

const QUIET_SECONDS = 5;
const LIMIT_SECONDS = 900;
const now = () => Date.now() / 1000;
const say = (text: string) => process.stderr.write(`${text}\n`);

/**
 * Waits until the map has nothing pending and the page has asked for nothing, and waited for nothing, for a while; since
 * when the map has had nothing pending, which no request shows, as the plan's steps arrive as events.
 */
async function quiet(page: Page) {
  const state = await page.waitForFunction(([still, limit]) => {
    const { asked } = window.openedSteps;
    const epoch = (performance.timeOrigin + performance.now()) / 1000;
    const pending = document.querySelector('[data-map-card]') === null
      || document.querySelector('[data-map-canvas] [aria-busy="true"]') !== null;
    if (pending) document.documentElement.dataset.pendingAt = String(epoch);
    const last = asked.map((each) => each.answered ?? each.abandoned ?? epoch);
    if (!pending && epoch - Math.max(...last) > still) return 'quiet';
    return epoch - performance.timeOrigin / 1000 > limit ? 'limit' : false;
  }, [QUIET_SECONDS, LIMIT_SECONDS] as const, { timeout: 0, polling: 250 });
  if (await state.jsonValue() === 'limit') say(`The window was still waiting after ${LIMIT_SECONDS} s; going on.`);
  return page.evaluate(() => Number(document.documentElement.dataset.pendingAt ?? performance.timeOrigin / 1000));
}

type Group = { collapsed?: boolean; hidden?: boolean; groups?: Group[] };
const expanded = (groups: Group[] = []): Group[] =>
  groups.map(({ collapsed, hidden, groups: inner, ...group }) => ({ ...group, ...inner && { groups: expanded(inner) } }));

/** Opens the project again with its groups expanded in this page's copy alone: to expand one in the map edits the project. */
async function reopenExpanded(page: Page) {
  const open = /\/api\/projects\/[^/]+\/op\/readProjectOpened$/;
  await page.route(open, async (route) => {
    const response = await route.fetch();
    const body = await response.json();
    const { presentation } = body.snapshot;
    if (presentation?.groups) presentation.groups = expanded(presentation.groups);
    await route.fulfill({ response, json: body });
  });
  await page.reload();
  await page.locator('[data-map-card]').first().waitFor({ timeout: 60_000 });
  await quiet(page);
  await page.unroute(open);
}

/** Every request the page has followed since it was loaded, with when the browser sent it, and those it refused. */
function followed(page: Page) {
  return page.evaluate(() => {
    const sent = new Map<string, PerformanceResourceTiming[]>();
    for (const entry of performance.getEntriesByType('resource') as PerformanceResourceTiming[]) {
      if (entry.requestStart === 0) continue;
      const { pathname } = new URL(entry.name);
      const same = sent.get(pathname);
      if (same) same.push(entry); else sent.set(pathname, [entry]);
    }
    const at = (time: number) => (performance.timeOrigin + time) / 1000;
    const { asked, refused } = window.openedSteps;
    return {
      refused,
      asked: asked.map((each) => {
        const away = (entry: PerformanceResourceTiming) => Math.abs(at(entry.startTime) - each.asked);
        const entry = sent.get(each.path)?.reduce((nearest, next) => away(next) < away(nearest) ? next : nearest);
        return { ...each, sent: entry && away(entry) < 0.25 ? at(entry.requestStart) : undefined };
      }),
    };
  });
}

const browser = await chromium.launch({ headless: true, args: ['--use-mock-keychain', '--password-store=basic'] });
try {
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  process.stdout.write('ready\n');
  const line = await new Promise<string>((resolve, reject) => {
    createInterface({ input: process.stdin }).once('line', resolve).once('close', () => reject(new Error('No window was given.')));
  });
  const { origin, ticket, pace } = JSON.parse(line) as { origin: string; ticket: string; pace: number };
  await page.addInitScript(followRequests, readPaths);
  await page.addInitScript(() => { window.openedSteps.step = 'first open'; });
  const opened = now();
  await page.goto(`${origin}/_desktop/connect#${ticket}`);
  await page.waitForURL(/\?project=/);
  await page.locator('[data-map-card]').first().waitFor({ timeout: LIMIT_SECONDS * 1000 });
  const drawn = now();
  const settled = await quiet(page);
  say('The first open is over; opening it again with its groups expanded.');
  const first = await followed(page);
  const reopened = now();
  await reopenExpanded(page);
  const kinds = await page.evaluate(async () => {
    const step = window.openedSteps.step;
    window.openedSteps.step = '';
    const project = new URLSearchParams(location.search).get('project')!;
    const { snapshot } = await (await fetch(`/api/projects/${encodeURIComponent(project)}/op/readProjectOpened`, { method: 'POST', body: '{}' })).json();
    window.openedSteps.step = step;
    const ids = [...document.querySelectorAll<HTMLElement>('[data-map-step]')].map((each) => each.dataset.mapStep!);
    return ids.filter((id) => id in snapshot.project.steps).map((id) => [id, snapshot.project.steps[id].kind as string] as const);
  });
  say(`Opening ${kinds.length} steps, which takes ${Math.ceil(kinds.length * pace / 60)} min.`);
  const stepping = now();
  for (const [index, [id, kind]] of kinds.entries()) {
    const due = stepping + (index + 1) * pace;
    await openStep(page, id, kind);
    await page.waitForTimeout(Math.max(0, due - now()) * 1000);
  }
  const closing = now();
  const last = await followed(page);
  await page.close();
  process.stdout.write(`${JSON.stringify({
    opened, drawn, settled, reopened, stepping, closing, steps: kinds.length,
    asked: [...first.asked, ...last.asked], refused: [...first.refused, ...last.refused],
  })}\n`);
} finally {
  await browser.close();
}
