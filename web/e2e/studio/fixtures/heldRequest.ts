import type { Page, Request, Route } from '@playwright/test';

/** Holds the first request to `path` whose body, or the request itself, `matches`, until `release` is called. */
export async function hold(page: Page, path: string, matches: (body: unknown, request: Request) => boolean) {
  let release!: () => void;
  const released = new Promise<void>((resolve) => { release = resolve; });
  let arrived!: () => void;
  const sent = new Promise<void>((resolve) => { arrived = resolve; });
  let held = false;
  await page.route((url) => url.pathname === path, async (route: Route) => {
    if (!held && matches(route.request().postDataJSON(), route.request())) {
      held = true;
      arrived();
      await released;
    }
    await route.fallback();
  });
  return { sent, release };
}

/** Whether a path of the project at `project` is one of its plan's two replies. */
export const isPlan = (project: string) => (path: string) =>
  path === `${project}/plan-structure` || path === `${project}/train-runs`;

/** Holds the first request for each reply of a plan, its structure and its results, whose URL `matches`. */
export async function holdPlan(page: Page, project: string, matches: (url: URL) => boolean = () => true) {
  const held = await Promise.all(['plan-structure', 'train-runs'].map((reply) =>
    hold(page, `${project}/${reply}`, (_, request) => request.method() === 'GET' && matches(new URL(request.url())))));
  return { sent: Promise.all(held.map(({ sent }) => sent)), release: () => held.forEach(({ release }) => release()) };
}
