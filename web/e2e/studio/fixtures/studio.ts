import { expect, test as base, type BrowserContext, type Page, type Response, type TestInfo } from '@playwright/test';
import { execFileSync, spawn, type ChildProcess } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { once } from 'node:events';
import { closeSync, openSync, readFileSync, rmSync } from 'node:fs';
import { readdir, readFile, writeFile } from 'node:fs/promises';
import { createServer } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { startFixtureRunner } from './python';
import { checkedTrainRuns } from './checkedRuns';
import { memberNames } from './stored';
import {
  type StudioActivityJob, type StudioJobSnapshot, type StudioProjectSnapshot,
  type ComponentListResponse, type StudioSavedTrainRuns, type StudioStepTrials,
} from '../../../src/generated/studioContracts';
import { studioName } from '../../../src/components/activity/studioVocabulary';

export const repo = fileURLToPath(new URL('../../../../', import.meta.url));

/** The e2e Python environment: the test Python task is installed, as a package registers one. */
export const pythonEnvironment = {
  ...process.env, PYTHONPATH: [`${repo}tests/support/plugins`, process.env.PYTHONPATH].filter(Boolean).join(':'),
};

/** The Python application each Studio instance serves. */
export type StudioBackend = 'app' | 'remote' | 'held' | 'conditions';

/** The file whose folder a Studio's folder dialog chooses; with no file, the dialog is cancelled. */
export function folderChoice(home: string) {
  return join(home, 'folder-choice');
}
/** `preview` serves the memoized production build; `dev` serves source modules through Vite. */
export type StudioFrontend = 'preview' | 'dev';

const backendModules: Record<StudioBackend, string> = {
  app: 'scripts.studio_dev',
  remote: 'web.e2e.studio.fixtures.remote_runs_backend',
  held: 'web.e2e.studio.fixtures.held_compile_backend',
  conditions: 'web.e2e.studio.fixtures.step_conditions_backend',
};

/**
 * Bounds a wait for a Job to reach a state. A Job reports only after its worker imports feedbax and, for programs the
 * shared JAX cache lacks, compiles: about 10 s alone, and up to several times that while the tier's other Jobs and
 * other work on the machine share the CPU.
 */
export const jobTimeout = 90_000;

/** Bounds a Studio's start: its backend imports feedbax and opens its home, about 10 s alone and longer under load. */
const launchTimeout = 60_000;

export type Studio = {
  origin: string;
  home: string;
  stopBackend(): Promise<void>;
  startBackend(): Promise<void>;
  serviceLog(): string;
};

function processId(text: string, owner: string): number {
  const pid = Number(text.trim());
  if (!Number.isSafeInteger(pid) || pid <= 1) throw new Error(`Invalid isolated ${owner} PID`);
  return pid;
}

async function loopbackPorts(count: number) {
  const servers = Array.from({ length: count }, () => createServer());
  try {
    return await Promise.all(servers.map(async (server) => {
      server.listen(0, '127.0.0.1');
      await once(server, 'listening');
      const address = server.address();
      if (address === null || typeof address === 'string') throw new Error('Expected a loopback TCP port');
      return address.port;
    }));
  } finally {
    for (const server of servers) server.close();
  }
}

async function stop(child: ChildProcess, log: () => string) {
  if (child.exitCode === null && child.signalCode === null) {
    const exited = once(child, 'exit');
    // A launcher paused for an outage takes the signal once it runs.
    child.kill('SIGCONT');
    child.kill('SIGTERM');
    await exited;
  }
  if (child.exitCode !== 0 && child.exitCode !== 143) {
    throw new Error(`Studio launcher exited with ${child.exitCode ?? child.signalCode}\n${log().slice(-4000)}`);
  }
}

/** Lists the processes still working in `home`, which a stopped Studio must not leave behind. */
function processesIn(home: string) {
  try {
    return execFileSync('pgrep', ['-lf', home]).toString().trim();
  } catch {
    return '';
  }
}

/**
 * Starts one Studio (frontend, backend and lazily its job host) in a private home that is
 * removed after its jobs settle on close.
 */
export async function launchStudio(backend: StudioBackend, frontend: StudioFrontend) {
  const [webPort, backendPort] = await loopbackPorts(2);
  const origin = `http://127.0.0.1:${webPort}`;
  const home = join(tmpdir(), `feedbax-studio-test-${randomUUID()}`);
  // Launchers write to a file rather than to pipes, so a descendant that outlives its launcher
  // cannot hold this worker open.
  const logPath = `${home}.log`;
  const logFd = openSync(logPath, 'a');
  const log = () => readFileSync(logPath, 'utf8');
  const python = join(repo, '.venv', 'bin', 'python');
  const healthy = async () => {
    try {
      const response = await fetch(`${origin}/api/health`, { signal: AbortSignal.timeout(1000) });
      await response.arrayBuffer();
      return response.ok;
    } catch {
      return false;
    }
  };
  const dist = process.env.FEEDBAX_STUDIO_E2E_DIST;
  if (frontend === 'preview' && dist === undefined) throw new Error('The Studio global setup did not build the frontend');
  const jaxCache = process.env.FEEDBAX_STUDIO_E2E_JAX_CACHE;
  if (jaxCache === undefined) throw new Error('The Studio global setup did not create the JAX cache');
  // The launcher is this child, not a uv process around it, so that pausing it pauses its supervision of the backend.
  const main = spawn(python, [
    '-B', '-m', backendModules[backend], '--home', home, '--port', String(webPort), '--backend-port', String(backendPort),
    '--folder-picker', `${python} -B ${join(repo, 'tests', 'support', 'folder_picker.py')} ${folderChoice(home)}`,
    '--remove-test-home', '--jax-cache', jaxCache, ...(frontend === 'preview' ? ['--preview-from', dist!] : []),
  ], {
    cwd: repo,
    env: { ...pythonEnvironment, FEEDBAX_OWNER_PID: String(process.pid), FEEDBAX_STUDIO_TEST_HOME: home },
    stdio: ['ignore', logFd, logFd],
  });
  while (!await healthy()) {
    if (main.exitCode !== null || main.signalCode !== null) {
      throw new Error(`Studio launcher exited with ${main.exitCode ?? main.signalCode}\n${log()}`);
    }
    await new Promise((done) => setTimeout(done, 50));
  }
  const studio: Studio = {
    origin,
    home,
    // The launcher starts a killed backend again, so it is paused until `startBackend` to hold the outage open.
    stopBackend: async () => {
      const recorded = await readFile(join(home, 'cache', 'backend.pid'), 'utf8');
      main.kill('SIGSTOP');
      process.kill(processId(recorded, 'backend'), 'SIGKILL');
      await expect.poll(healthy).toBe(false);
    },
    startBackend: async () => {
      main.kill('SIGCONT');
      await expect.poll(healthy, { timeout: launchTimeout }).toBe(true);
    },
    serviceLog: log,
  };
  return {
    studio,
    close: async () => {
      try {
        await stop(main, log);
      } finally {
        closeSync(logFd);
      }
      const survivors = processesIn(home);
      if (survivors) throw new Error(`Studio processes outlived their launcher in ${home}:\n${survivors}\n${log().slice(-4000)}`);
      rmSync(logPath);
    },
  };
}

/**
 * Traces are off; `FEEDBAX_STUDIO_TRACE=<spec file>[,<spec file>…]` records one for each failing
 * test in those specs. Tracing the context here, not through the worker-scoped `trace` option, keeps the spec
 * in the shared workers and their Studio.
 *
 * `FEEDBAX_STUDIO_CPU_THROTTLE=<rate>` slows every page's CPU by that factor, to reproduce what a spec does under load.
 */
const traced = base.extend<{ namedTrace: void; cpuThrottle: void }, { fixtureRunner: void }>({
  cpuThrottle: [async ({ context }, use) => {
    const rate = Number(process.env.FEEDBAX_STUDIO_CPU_THROTTLE ?? 1);
    if (!(rate >= 1)) throw new Error('FEEDBAX_STUDIO_CPU_THROTTLE must be a number of at least 1.');
    const throttle = async (page: Page) => {
      const session = await context.newCDPSession(page);
      await session.send('Emulation.setCPUThrottlingRate', { rate });
    };
    if (rate > 1) {
      context.on('page', (page) => void throttle(page));
      await Promise.all(context.pages().map(throttle));
    }
    await use();
  }, { auto: true }],
  fixtureRunner: [async ({}, use) => {
    startFixtureRunner();
    await use();
  }, { scope: 'worker', auto: true }],
  namedTrace: [async ({ context }, use, info) => {
    const spec = process.env.FEEDBAX_STUDIO_TRACE;
    const on = spec !== undefined && spec.split(',').some((name) => info.file.endsWith(name));
    if (on) await context.tracing.start({ screenshots: true, snapshots: true, sources: true });
    await use();
    if (!on) return;
    if (info.status === info.expectedStatus) {
      await context.tracing.stop();
    } else {
      const path = info.outputPath('trace.zip');
      await context.tracing.stop({ path });
      await info.attach('trace', { path, contentType: 'application/zip' });
    }
  }, { auto: true }],
});

/** Job statuses that hold a place in the Host's queue or a compute slot. */
const unsettled = new Set<StudioActivityJob['status']>([
  'queued', 'awaiting_authorization', 'blocked', 'waiting', 'starting', 'running', 'stopping', 'collecting',
]);

async function unsettledJobs(origin: string) {
  const response = await fetch(`${origin}/api/jobs`);
  if (!response.ok) throw new Error(`Listing the Studio's Jobs failed with ${response.status}: ${await response.text()}`);
  return (await response.json() as StudioJobSnapshot).jobs.filter((job) => unsettled.has(job.status));
}

/**
 * Force-stops every Job a test left in its worker's shared queue and waits until none holds a place,
 * so the worker's next test starts on an empty queue whether this one passed or failed.
 */
async function settleJobs(origin: string) {
  const left = await unsettledJobs(origin);
  if (!left.length) return;
  const stopping = left.filter((job) => job.status !== 'stopping');
  if (stopping.length) {
    const response = await fetch(`${origin}/api/jobs/stop`, {
      method: 'POST', headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ job_ids: stopping.map((job) => job.job_id), mode: 'force' }),
    });
    if (response.status !== 202) throw new Error(`Stopping leftover Jobs failed with ${response.status}: ${await response.text()}`);
  }
  await expect.poll(async () => (await unsettledJobs(origin)).map((job) => `${job.label}: ${job.status}`),
    { message: 'Jobs a test left behind settle after a force stop' }).toEqual([]);
}

const snapshotRoute = /^\/api\/projects(?:\/[^/]+(?:\/(?:open|rename|files|history\/replay|members(?:\/command)?|model\/(?:edit|undo)|loaded-models\/import))?)?$/;
const planRoute = /^\/api\/projects\/([^/]+)\/train-runs$/;


/**
 * The ids the plan generates for the members of families, which no document stores (trials and evaluation conditions),
 * leaving out an id that is its own name.
 */
async function generatedIds(origin: string, project: string, { revision, window_map: map }: StudioSavedTrainRuns) {
  const lists = await Promise.all((map?.steps ?? []).map(async ({ variant, step_id: step }) => {
    const query = new URLSearchParams({ revision, variant, step });
    // A test can leave its Studio stopped, or its project at a later revision than its last plan.
    const response = await fetch(`${origin}/api/projects/${encodeURIComponent(project)}/step-trials?${query}`).catch(() => undefined);
    if (!response?.ok) return [];
    const { conditions, recorded } = await response.json() as StudioStepTrials;
    return [conditions, ...recorded].flat();
  }));
  return lists.flat().flatMap(({ id, name }) => id === name ? [] : [id]);
}

type ShownNames = { keys: string[]; ports: string[]; layerNames: string[]; generated: string[] };

/**
 * The visible text and tooltips in `page` that show a member key or a generated id as a name: text that equals a key,
 * or contains a generated id or a lowered Set member's id (`set-<hex>`), outside inputs and expression fields. A port id
 * is a leak only as the text of an element that names a port, which the component marks `data-port-name`.
 */
async function leakedNames(page: Page, names: ShownNames) {
  return page.evaluate(({ keys, ports, layerNames, generated }) => {
    const members = new Set(keys);
    const portIds = new Set(ports);
    const layers = new Set(layerNames);
    const lowered = /\bset-[0-9a-f]{3,}/;
    // A long id is shown cut short with an ellipsis; the token before it is a prefix of the id.
    const cut = /([^\s…]+)…/g;
    // An id built from the parts of a family (`reach-0-0--kick-bank=drift`) is found inside other text. A bare one is a
    // position, such as a sampled trial's, which text shows as a number.
    const built = generated.filter((id) => /[-=]/.test(id) && id.length >= 4);
    const leaks = (value: string) => members.has(value) || lowered.test(value) || built.some((id) => value.includes(id))
      || [...value.matchAll(cut)].some(([, prefix]) => /[-=]/.test(prefix) && prefix.length >= 6
        && built.some((id) => id.startsWith(prefix)));
    const exempt = (element: Element) => !!element.closest('input, textarea, [contenteditable], .sr-only')
      // The title names the project itself, which can share a name with one of its members.
      || !!element.closest('.studio-window-bar__project h1');
    const place = (element: Element) => [element.localName, ...element.classList].join('.');
    const found = new Set<string>();
    const nodes = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    const range = document.createRange();
    while (nodes.nextNode()) {
      const node = nodes.currentNode;
      const value = node.textContent?.trim();
      const parent = node.parentElement;
      if (!value || !parent || exempt(parent)) continue;
      if (!leaks(value) && !(portIds.has(value) && parent.closest('[data-port-name]'))) continue;
      // A figure layer can have the same authored name as a different member's key.
      if (layers.has(value) && parent.closest('[data-node]')?.getAttribute('data-node') === JSON.stringify(['layer', value])) continue;
      if (getComputedStyle(parent).visibility !== 'visible') continue;
      range.selectNodeContents(node);
      if (Array.from(range.getClientRects()).some(({ width, height }) => width > 0 && height > 0)) found.add(`${value} in ${place(parent)}`);
    }
    // A tooltip or an accessible name is shown text too, though no text node holds it until it is shown.
    const named = ['data-app-tip', 'aria-label', 'aria-description', 'title'];
    for (const element of document.body.querySelectorAll(named.map((name) => `[${name}]`).join(', '))) {
      if (exempt(element) || !element.getClientRects().length) continue;
      for (const name of named) {
        const value = element.getAttribute(name)?.trim();
        if (value && leaks(value)) found.add(`${value} in ${name} of ${place(element)}`);
      }
    }
    return [...found];
  }, names);
}

/**
 * The pickers whose choices and marks are shown only while open: the trial picker and each slot header's document
 * picker. Each is opened in turn and closed again.
 */
const pickers = (page: Page) => [
  page.getByRole('group', { name: studioName('clock'), exact: true }).getByRole('button', { name: /^Trial / }),
  ...[0, 1].map((index) => page.locator('.studio-window-slot__header button[data-document]').nth(index)),
];

/**
 * Checks that the open Studio pages show no member key or generated id as a name, now, with each picker of `pickers`
 * opened in turn. The fixture also checks each page as the test leaves it, with its pickers as they are.
 */
export type MemberLabels = (where?: string) => Promise<void>;

/**
 * The port ids the component types register, as the Service's component read gives them, leaving out an id that is
 * also some port's label. A port is named by its registered label, so a port's name that shows its id is a leak.
 */
async function registryPortIds(origin: string) {
  const response = await fetch(`${origin}/api/components`);
  if (!response.ok) throw new Error(`The component read failed: ${response.status} ${await response.text()}`);
  const { data } = await response.json() as ComponentListResponse;
  const types = data.components.flatMap(({ port_types, dynamic_port_policy }) => [
    ...Object.entries(port_types?.inputs ?? {}), ...Object.entries(port_types?.outputs ?? {}),
    ...dynamic_port_policy ? [['', dynamic_port_policy.dynamic_port_type] as const] : [],
  ]);
  const labels = new Set(types.map(([, { label }]) => label));
  return new Set(types.map(([id]) => id).filter((id) => id && !labels.has(id)));
}

/** Reads the snapshots and plans the browser already requested, then checks the visible text in each open Studio page. */
async function checkMemberLabels({ context, studio }: { context: BrowserContext; studio: Studio }, use: (check: MemberLabels) => Promise<void>) {
  let ports: Promise<Set<string>> | undefined;
  const reads: Promise<void>[] = [];
  const latest = new Map<string, { order: number; members: ReturnType<typeof memberNames> }>();
  /** The revision of each project's latest plan read, whose every step is read again when the page is checked. */
  const planned = new Map<string, string>();
  /** The data role keys of the figures the plan lowers, template figures' among them, which no snapshot stores. */
  const roles = new Map<string, Set<string>>();
  const read = (response: Response) => {
    const { origin, pathname, searchParams } = new URL(response.url());
    if (origin !== studio.origin || !response.ok()) return;
    const plan = planRoute.exec(pathname);
    if (plan) {
      if (response.request().method() === 'GET') planned.set(decodeURIComponent(plan[1]), searchParams.get('revision')!);
      return;
    }
    if (!snapshotRoute.test(pathname)) return;
    const order = reads.length;
    reads.push(response.json().catch(() => undefined).then(async (body) => {
      // Some specs abort requests and some matching routes also return a list. A write answers with the members it
      // changed, so the project it leaves is read as it is saved.
      const reply = body?.snapshot ?? body?.members ?? body?.result?.members ?? body;
      const snapshot = (reply?.project_id && !reply.project && reply.documents
        ? await fetch(`${origin}/api/projects/${encodeURIComponent(reply.project_id)}`).then((saved) => saved.ok ? saved.json() : undefined, () => undefined)
        : reply) as StudioProjectSnapshot | undefined;
      if (!snapshot?.project || !snapshot.variant_names) return;
      if ((latest.get(snapshot.project_id)?.order ?? -1) < order) {
        latest.set(snapshot.project_id, { order, members: memberNames(snapshot) });
      }
    }));
  };
  const check = async (where?: string, open = true) => {
    await Promise.all(reads);
    for (const page of context.pages()) {
      if (page.isClosed()) continue;
      const url = new URL(page.url());
      const shown = url.searchParams.get('project');
      const members = url.origin === studio.origin && shown ? latest.get(shown)?.members : undefined;
      if (!members) continue;
      // A test can leave its Studio stopped, or its project at a later revision than its last plan.
      const revision = planned.get(shown!);
      const plan = revision === undefined ? undefined
        : await checkedTrainRuns(studio.origin, `/api/projects/${encodeURIComponent(shown!)}`, revision).catch(() => undefined);
      const known = roles.get(shown!) ?? new Set();
      for (const { data } of plan?.window_map?.analysis_figures ?? []) for (const { id, name } of data) if (id !== name) known.add(id);
      roles.set(shown!, known);
      ports ??= registryPortIds(studio.origin);
      const keys = new Set([...members.keys, ...[...roles.get(shown!) ?? []].filter((id) => !members.labels.has(id))]);
      const portIds = [...await ports].filter((id) => !keys.has(id) && !members.labels.has(id));
      // A generated id that is also an authored key, such as a plain trial's, is held to the key's rule.
      const ids = (plan ? [...new Set(await generatedIds(studio.origin, shown!, plan))] : []).filter((id) => !keys.has(id) && !members.labels.has(id));
      if (!keys.size && !portIds.length && !ids.length) continue;
      const names = { keys: [...keys], ports: portIds, layerNames: members.layerNames, generated: ids };
      const leaked = new Set(await leakedNames(page, names));
      for (const picker of open ? pickers(page) : []) {
        if (!await picker.isVisible() || !await picker.isEnabled()) continue;
        await picker.click();
        await expect(picker).toHaveAttribute('aria-expanded', 'true');
        for (const leak of await leakedNames(page, names)) leaked.add(leak);
        await page.keyboard.press('Escape');
        await expect(picker).not.toHaveAttribute('aria-expanded', 'true');
      }
      expect.soft([...leaked], `${where ? `${where}: ` : ''}Studio shows member keys or generated ids as names`).toEqual([]);
    }
  };
  context.on('response', read);
  try {
    await use(check);
  } finally {
    context.off('response', read);
    await check(undefined, false);
  }
}

type WorkerFixtures = { studioBackend: StudioBackend; studioFrontend: StudioFrontend; studio: Studio };

/** Attaches `log`, the Studio's process log from the test's start on, to `info` when the test failed. */
async function attachServiceLog(info: TestInfo, log: string) {
  const path = info.outputPath('studio.log');
  await writeFile(path, log);
  await info.attach('Studio process log', { path, contentType: 'text/plain' });
}

const failed = (info: TestInfo) => info.status !== info.expectedStatus;

/** Each worker owns one Studio; tests in the worker share its home and job host, and each leaves the queue empty. */
export const test = traced.extend<{ settledJobs: void; memberLabels: MemberLabels; serviceLog: void }, WorkerFixtures>({
  // The worker's Studio log from this test's start on. The checks that run as a test ends depend on it, so it is read
  // after them and a failure of theirs attaches it too.
  serviceLog: [async ({ studio }, use, info) => {
    const start = studio.serviceLog().length;
    await use();
    if (failed(info)) await attachServiceLog(info, studio.serviceLog().slice(start) + await workerLogs(studio.home));
  }, { auto: true }],
  memberLabels: [async ({ context, studio, serviceLog: _ }, use) => checkMemberLabels({ context, studio }, use), { auto: true }],
  settledJobs: [async ({ studio, serviceLog: _ }, use) => {
    await use();
    await settleJobs(studio.origin);
  }, { auto: true }],
  studioBackend: ['app', { scope: 'worker', option: true }],
  studioFrontend: ['preview', { scope: 'worker', option: true }],
  studio: [async ({ studioBackend, studioFrontend }, use) => {
    const { studio, close } = await launchStudio(studioBackend, studioFrontend);
    try {
      await use(studio);
    } finally {
      await close();
    }
  }, { scope: 'worker', timeout: launchTimeout }],
  baseURL: async ({ studio }, use) => {
    await use(studio.origin);
  },
});

async function workerLogs(home: string) {
  const root = join(home, 'state', 'host', 'workers');
  const tokens = await readdir(root).catch(() => []);
  const logs = await Promise.all(tokens.map(async (token) =>
    `\n--- Host worker ${token}\n` + await readFile(join(root, token, 'startup.log'), 'utf8').catch(() => '')));
  return logs.join('');
}

/** Each test owns its Studio, for tests that stop and restart the backend. */
export const isolatedTest = traced.extend<{ studio: Studio; memberLabels: MemberLabels }>({
  memberLabels: [checkMemberLabels, { auto: true }],
  studio: [async ({}, use, info) => {
    const { studio, close } = await launchStudio('app', 'preview');
    try {
      await use(studio);
    } finally {
      const log = failed(info) ? studio.serviceLog() + await workerLogs(studio.home) : undefined;
      try {
        await close();
      } finally {
        if (log !== undefined) await attachServiceLog(info, log);
      }
    }
  }, { timeout: launchTimeout }],
  baseURL: async ({ studio }, use) => {
    await use(studio.origin);
  },
});

export { expect };
