import { expect, test } from './fixtures/studio';
import { runPython } from './fixtures/python';
import { type Page } from '@playwright/test';
import { readFile, rename } from 'node:fs/promises';
import { join } from 'node:path';
import type { openProjectEditor } from '../../src/features/projectFolder/openProjectEditor';
import type { JsonValue, NamedFileCreation, StudioProjectSnapshot } from '../../src/generated/studioContracts';
import { fixture } from './fixtures/canonicalTrain';
import { trainWithoutDocuments } from './fixtures/seeds/projectFolderController';
import { stepOf, thaw } from './fixtures/seeds/registry';
import { storedProject } from './fixtures/serviceViews';
import { documentKeys, storedDocument, storedStep, storedValue, trainPlan } from './fixtures/stored';
import { readSaved, recordProjectRequests } from './fixtures/page';
import { studioName } from '../../src/components/activity/studioVocabulary';

test.use({ studioFrontend: 'dev' });
// Every test here needs a Studio of its own kind, which is why each is tagged @jobs; they share one worker.
test.describe.configure({ mode: 'default' });

// Model documents change only through addressed Model operations, and an edit under a list does
// not survive an outside change, so these file-level edits change the Train step's batch size.
const batchPath = '/base/inline/training_config/batch_size';
type Probe = {
  folderEditor: Awaited<ReturnType<typeof openProjectEditor>>;
  renameCommand?: ReturnType<Probe['folderEditor']['editor']['rename']>;
};

/** A file or value handed to the page, whose argument type is not checked against it. */
const inPage = (file: NamedFileCreation | JsonValue | undefined): unknown => file;

async function folderFixture(action: 'seed' | 'read' | 'write-batch', root: string, ...arguments_: string[]) {
  return { stdout: await runPython({ path: 'web/e2e/studio/fixtures/folder_project.py' }, [action, root, ...arguments_]) };
}

async function open(page: Page, id: string) {
  await page.evaluate(async (projectId) => {
    const entry = '/src/features/projectFolder/openProjectEditor.ts';
    const folder = await import(entry) as { openProjectEditor: typeof openProjectEditor };
    (window as typeof window & Probe).folderEditor = await folder.openProjectEditor(projectId, new AbortController().signal);
  }, id);
}

async function state(page: Page) {
  const { saved, draft, outside, ...rest } = await page.evaluate(() => {
    const editor = (window as typeof window & Probe).folderEditor.editor;
    const { saved, draft, outside, pending, configuration, undoName } = editor.getSnapshot();
    return {
      saved: saved.project, draft, outside: outside?.project ?? null,
      pending, revision: saved.revision, id: saved.project_id, name: configuration.project, undoName,
    };
  });
  const batch = (project: StudioProjectSnapshot['project']) => storedValue({ project }, { kind: 'step', id: 'train' }, batchPath);
  return { ...rest, saved: batch(saved), draft: batch(draft), outside: outside ? batch(outside) : null };
}

async function outsideWrite(root: string, batch: number) {
  await folderFixture('write-batch', root, String(batch));
}

test('File Rename marks invalid names and refuses a stale dialog', { tag: '@slow' }, async ({ page, request, studio }, info) => {
  const created = await request.post('/api/op/newProject', { data: { name: 'rename-validation' } });
  expect(created.status(), await created.text()).toBe(201);
  const { snapshot, configuration } = await created.json();
  const projectId = snapshot.project_id;
  const root = join(studio.home, 'state', 'web', 'projects', configuration.project);
  const declaration = join(root, `${configuration.project}.feedbax`);
  const bytes = await readFile(declaration);

  await page.addInitScript(() => {
    type Host = NonNullable<Window['__FEEDBAX_STUDIO_MENU__']>;
    const probe = window as Window & { studioMenuSnapshot?: Parameters<Host['publish']>[0]; documentMoves?: number };
    probe.documentMoves = 0;
    const bridge: Host = {
      publish: async (snapshot) => { probe.studioMenuSnapshot = snapshot; },
      windowAction: async ({ kind }) => { if (kind === 'representedDocument') probe.documentMoves! += 1; },
    };
    Object.defineProperty(window, '__FEEDBAX_STUDIO_MENU__', { value: bridge });
  });
  await page.goto(`/?project=${projectId}`);
  const requests = recordProjectRequests(page);
  /** How often the page has told the native host that its declaration moved. */
  const moves = () => page.evaluate(() => (window as Window & { documentMoves?: number }).documentMoves!);

  async function chooseRename() {
    await page.waitForFunction(() => {
      type Host = NonNullable<Window['__FEEDBAX_STUDIO_MENU__']>;
      const { studioMenuSnapshot: snapshot } = window as Window & {
        studioMenuSnapshot?: Parameters<Host['publish']>[0];
      };
      if (!snapshot?.sections.find(({ title }) => title === 'File')?.items.find(({ id }) => id === 'rename')?.enabled) {
        return false;
      }
      window.dispatchEvent(new CustomEvent('studio-native-command', { detail: { id: 'rename', scope: snapshot.scope } }));
      return true;
    });
    await expect(dialog).toBeVisible();
  }

  const dialog = page.getByRole('dialog', { name: studioName('rename'), exact: true });
  const name = dialog.getByRole('textbox', { name: studioName('name') });
  const submit = dialog.getByRole('button', { name: studioName('rename'), exact: true });
  await chooseRename();
  await expect(name).toHaveValue(configuration.project);
  await name.fill('Reaching (test)');
  await submit.click();
  await expect(name).toHaveAttribute('aria-invalid', 'true');
  await expect(name).toHaveAccessibleDescription(/names use letters, digits, underscores, and hyphens/);
  await expect(name).toHaveValue('Reaching (test)');
  expect(await readFile(declaration)).toEqual(bytes);
  await name.fill('stale-draft');
  await expect(name).not.toHaveAttribute('aria-invalid', 'true');
  const outside = join(root, 'outside.feedbax');
  const loaded = await moves();
  expect(loaded).toBeGreaterThan(0);
  await rename(declaration, outside);
  await expect(submit).toBeDisabled();
  expect(await moves()).toBe(loaded + 1);
  await expect(dialog.getByRole('alert')).toContainText('Project changed during this edit');
  await expect(name).toHaveValue('stale-draft');
  await page.keyboard.press('Escape');
  await expect(dialog).toBeHidden();

  await chooseRename();
  await expect(name).toHaveValue('outside');
  await name.fill('renamed');
  await submit.click();
  await expect(dialog).toBeHidden();
  expect(await readFile(join(root, 'renamed.feedbax'))).toEqual(bytes);
  // A Rename is answered with the members it changed and the new name, which the window takes: it reads no project.
  await page.waitForTimeout(500);
  expect(requests.readsAfter('POST', '/op/renameProject')).toEqual([]);
  expect(await moves()).toBe(loaded + 2);
  await expect(readFile(outside)).rejects.toMatchObject({ code: 'ENOENT' });
  await page.reload();
  await chooseRename();
  await expect(name).toHaveValue('renamed');
});

test('M2 folder controller settles, reopens, observes disk changes, and resolves a stale edit', { tag: '@slow' }, async ({ page, studio }, info) => {
  const alias = 'controller-reach';
  const root = join(studio.home, 'state', 'web', 'projects', alias);
  await folderFixture('seed', root);
  await page.goto('/');
  await open(page, alias);
  const { id: projectId, saved } = await state(page);
  expect(saved).toBe(4);
  await page.evaluate(({ path }) => {
    (window as typeof window & Probe).folderEditor.editor.edit({ kind: 'step', id: 'train' }, 'Batch Size', [{ op: 'replace', path, value: 3 }]);
  }, { path: batchPath });
  await expect.poll(() => state(page)).toMatchObject({ saved: 3, draft: 3, pending: 0 });
  await page.reload();
  await open(page, projectId);
  expect((await state(page)).saved).toBe(3);

  await outsideWrite(root, 4);
  await expect.poll(() => state(page)).toMatchObject({ saved: 4, draft: 4, outside: null, pending: 0 });

  const routePath = `**/api/projects/${projectId}`;
  let competed = false;
  await page.route(routePath, async (route) => {
    if (route.request().method() === 'PATCH' && !competed) {
      competed = true;
      await outsideWrite(root, 5);
    }
    await route.continue();
  });
  const refused = await page.evaluate(async ({ path }) => {
    const editor = (window as typeof window & Probe).folderEditor.editor;
    editor.edit({ kind: 'step', id: 'train' }, 'Batch Size', [{ op: 'replace', path, value: 6 }]);
    try { await editor.flush(); } catch (error) { return (error as { status?: number }).status; }
    return null;
  }, { path: batchPath });
  expect(refused).toBe(409);
  expect(competed).toBe(true);
  expect(await state(page)).toMatchObject({ saved: 4, draft: 6, outside: 5, pending: 1 });
  await page.unroute(routePath);

  const revisions = await page.evaluate(async () => {
    const editor = (window as typeof window & Probe).folderEditor.editor;
    await editor.keep('edits');
    const saved = await editor.flush();
    editor.undo();
    const undone = await editor.flush();
    return { saved, undone };
  });
  expect(revisions.undone).not.toBe(revisions.saved);
  expect(await state(page)).toMatchObject({ saved: 5, draft: 5, outside: null, revision: revisions.undone });
  const { stdout } = await folderFixture('read', root);
  expect(JSON.parse(stdout)).toEqual({ batch: 5, revision: revisions.undone });
  await page.evaluate(() => (window as typeof window & Probe).folderEditor.close());
});

test('M2 managed commands preserve edits, identity and names across Rename and reopen', { tag: '@slow' }, async ({ page, request, studio }, info) => {
  const projects = join(studio.home, 'state', 'web', 'projects');
  const alias = 'commands-reach';
  const root = join(projects, alias);
  await folderFixture('seed', root);
  await page.goto('/');

  const blank = await page.evaluate(async () => {
    const entry = '/src/features/projectFolder/openProjectEditor.ts';
    const folder = await import(entry) as typeof import('../../src/features/projectFolder/openProjectEditor');
    const session = await folder.newProjectEditor('managed-commands', new AbortController().signal);
    const original = session.editor.getSnapshot();
    const renamed = await session.editor.rename('blank-name');
    session.close();
    const reopened = await folder.openProjectEditor(original.saved.project_id, new AbortController().signal);
    const after = reopened.editor.getSnapshot();
    reopened.close();
    return {
      original: original.saved, initialName: original.configuration.project, renamed,
      after: { configuration: after.configuration, snapshot: after.saved },
    };
  });
  expect(blank.renamed.configuration.project).toBe('blank-name');
  expect(blank.after).toEqual(blank.renamed);
  expect(blank.renamed.snapshot).toMatchObject({
    project_id: blank.original.project_id, file_revisions: [],
  });

  await open(page, alias);
  const { id: projectId } = await state(page);
  const renamePath = `**/api/projects/${projectId}/op/renameProject`;
  const renameSeen = page.waitForRequest(renamePath);
  let releaseRename!: () => void;
  const renameGate = new Promise<void>((resolve) => { releaseRename = resolve; });
  await page.route(renamePath, async (route) => { await renameGate; await route.continue(); });
  try {
    await page.evaluate((path) => {
      const probe = window as typeof window & Probe;
      probe.folderEditor.editor.edit({ kind: 'step', id: 'train' }, 'Before Rename', [{ op: 'replace', path, value: 3 }]);
      probe.renameCommand = probe.folderEditor.editor.rename('renamed');
    }, batchPath);
    const sent = await renameSeen;
    const before = await state(page);
    expect(before).toMatchObject({ saved: 3, pending: 0 });
    expect(sent.postDataJSON()).toEqual({ name: 'renamed', revision: before.revision });
    await page.evaluate((path) => {
      (window as typeof window & Probe).folderEditor.editor.edit(
        { kind: 'step', id: 'train' }, 'During Rename', [{ op: 'replace', path, value: 4 }],
      );
    }, batchPath);
  } finally {
    releaseRename();
  }
  await page.evaluate(async () => {
    const probe = window as typeof window & Probe;
    await probe.renameCommand;
    await probe.folderEditor.editor.flush();
  });
  await page.unroute(renamePath);
  expect(await state(page)).toMatchObject({ id: projectId, name: 'renamed', saved: 4, pending: 0, undoName: 'During Rename' });

  await page.route(renamePath, async (route) => {
    const { revision } = route.request().postDataJSON() as { revision: string };
    const competing = await request.post(`/api/projects/${projectId}/op/renameProject`, {
      data: { name: 'competing-name', revision },
    });
    expect(competing.ok()).toBe(true);
    await route.continue();
  });
  const refused = await page.evaluate(async () => {
    try { await (window as typeof window & Probe).folderEditor.editor.rename('stale-name'); }
    catch (error) { return (error as { status?: number }).status; }
    return null;
  });
  expect(refused).toBe(409);
  expect(await state(page)).toMatchObject({ name: 'competing-name', saved: 4, pending: 0, undoName: 'During Rename' });
  await page.unroute(renamePath);

  let requests = 0;
  await page.route(renamePath, async (route) => {
    requests++;
    const response = await route.fetch();
    expect(response.ok()).toBe(true);
    await route.abort('failed');
  });
  const recoveredName = await page.evaluate(async () => {
    const result = await (window as typeof window & Probe).folderEditor.editor.rename('ack-lost');
    return result.configuration.project;
  });
  expect(recoveredName).toBe('ack-lost');
  expect(requests).toBe(1);
  await page.unroute(renamePath);

  const openPath = `**/api/projects/${projectId}/op/readProjectOpened`;
  let seenOpen!: () => void;
  const openSeen = new Promise<void>((resolve) => { seenOpen = resolve; });
  let releaseOpen!: () => void;
  const openGate = new Promise<void>((resolve) => { releaseOpen = resolve; });
  let held = false;
  await page.route(openPath, async (route) => {
    const response = await route.fetch();
    if (!held && (await response.json()).configuration.project === 'outside-name') {
      held = true;
      seenOpen();
      await openGate;
    }
    await route.fulfill({ response });
  });
  try {
    const outside = await request.post(`/api/projects/${projectId}/op/renameProject`, {
      data: { name: 'outside-name', revision: (await state(page)).revision },
    });
    expect(outside.ok()).toBe(true);
    await openSeen;
    await page.evaluate((path) => {
      (window as typeof window & Probe).folderEditor.editor.edit(
        { kind: 'step', id: 'train' }, 'During Open', [{ op: 'replace', path, value: 5 }],
      );
    }, batchPath);
  } finally {
    releaseOpen();
  }
  await page.evaluate(() => (window as typeof window & Probe).folderEditor.editor.flush());
  await page.unroute(openPath);
  expect(await state(page)).toMatchObject({ name: 'outside-name', saved: 5, pending: 0, outside: null });

  const revision = await page.evaluate(async () => {
    const { editor, close } = (window as typeof window & Probe).folderEditor;
    editor.undo();
    const revision = await editor.flush();
    close();
    return revision;
  });
  const { stdout } = await folderFixture('read', root);
  expect(JSON.parse(stdout)).toEqual({ batch: 4, revision });
  await page.reload();
  await open(page, projectId);
  expect(await state(page)).toMatchObject({ id: projectId, name: 'outside-name', saved: 4, revision });
  await page.evaluate(() => (window as typeof window & Probe).folderEditor.close());
});

test('M2 managed New authors a Train with named trial documents', { tag: '@slow' }, async ({ page, request, studio }, info) => {
  const seeds = await fixture('ordinary-files', '8');
  const files = thaw(seeds);
  const [model, task, objective] = files;
  const definedTrain = stepOf(files, 'train');
  if (!('inline' in definedTrain.base)) throw new Error('The ordinary Train binds its documents inline');
  const [train] = thaw(await trainWithoutDocuments());
  const stored = { project: await storedProject(request, seeds) };
  await page.goto('/');
  const id: string = await page.evaluate(async (file) => {
    const entry = '/src/features/projectFolder/openProjectEditor.ts';
    const folder = await import(entry) as typeof import('../../src/features/projectFolder/openProjectEditor');
    const session = await folder.newProjectEditor('named-train', new AbortController().signal);
    (window as typeof window & Probe).folderEditor = session;
    const result = { snapshot: await session.editor.createFiles('New Step', [file as NamedFileCreation], session.editor.getSnapshot().saved.revision) };
    return result.snapshot.project_id;
  }, inPage(train));
  const projectPath = `/api/projects/${id}`;
  expect(storedStep(await readSaved(request, projectPath), train!.id)).toEqual(stepOf([train!], train!.id));
  const path = `${projectPath}/op/createProjectFiles`;
  const routePath = `**${path}`;
  await page.route(routePath, async (route) => {
    const { revision } = route.request().postDataJSON() as { revision: string };
    const competing = await request.post(path, { data: { revision, files: [task] } });
    expect(competing.status()).toBe(201);
    await route.continue();
  });
  const refusal = await page.evaluate(async (file) => {
    try {
      const { editor } = (window as typeof window & Probe).folderEditor;
      await editor.createFiles('New Model', [file as NamedFileCreation], editor.getSnapshot().saved.revision);
    }
    catch (error) { return (error as { status?: number }).status; }
    return null;
  }, inPage(model));
  expect(refusal).toBe(409);
  const competed = await readSaved(request, projectPath);
  expect(storedDocument(competed, task!.id)).toEqual(storedDocument(stored, task!.id));
  expect(documentKeys(competed)).not.toContain(model!.id);
  await page.unroute(routePath);

  let requests = 0;
  await page.route(routePath, async (route) => {
    requests++;
    const response = await route.fetch();
    expect(response.status()).toBe(201);
    await route.abort('failed');
  });
  await page.evaluate(async (file) => {
    const { editor } = (window as typeof window & Probe).folderEditor;
    // The refused creation reads the project again; its revision is the saved one once that read has landed.
    await editor.createFiles('New Model', [file as NamedFileCreation], await editor.flush());
  }, inPage(model));
  await page.unroute(routePath);
  const saved = await page.evaluate(async ([file, inline]) => {
    const probe = window as typeof window & Probe;
    const { editor } = probe.folderEditor;
    editor.edit({ kind: 'step', id: 'train' }, 'Bind Trial Documents', [
      { op: 'replace', path: '/base/inline', value: inline as JsonValue },
    ]);
    await editor.flush();
    await editor.createFiles('New Objective', [file as NamedFileCreation], editor.getSnapshot().saved.revision);
    const result = editor.getSnapshot();
    probe.folderEditor.close();
    return result;
  }, [inPage(objective), inPage(definedTrain.base.inline)] as const);
  expect(requests).toBe(1);
  expect(saved).toMatchObject({ outside: null, pending: 0, undoName: 'New Objective' });
  expect(saved.saved.project).toEqual(stored.project);
  const plan = await trainPlan(request, `/api/projects/${id}`, saved.saved.revision);
  expect(plan.window_map?.problems).toEqual([]);
  expect(plan.rows).toMatchObject([{ status: 'not_run', request_id: expect.any(String) }]);
  await page.reload();
  await open(page, id);
  const reopened = await page.evaluate(() => {
    const { editor, close } = (window as typeof window & Probe).folderEditor;
    const snapshot = editor.getSnapshot().saved;
    close();
    return snapshot;
  });
  expect(reopened).toEqual(saved.saved);
});
