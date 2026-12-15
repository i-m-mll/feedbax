// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { readProjectFolder } from '@/api/projectFolders';
import { ApiRequestError } from '@/api/request';
import type { StudioProjectDocument, StudioProjectDocumentsChanged, StudioProjectOpened } from '@/generated/studioContracts';
import type { StudioJobMessage } from '@/jobs/studioJobConnection';
import { bindProjectEditor } from './openProjectEditor';

const port = vi.hoisted(() => ({
  onmessage: null as ((event: { data: StudioJobMessage }) => void) | null, postMessage: vi.fn(), close: vi.fn(),
}));
vi.mock('@/jobs/studioJobStream', () => ({ openJobPort: () => port }));
vi.mock('@/api/projectFolders', async (original) => ({ ...await original<object>(), readProjectFolder: vi.fn() }));

const at = (position: number) => ({ instance: 'backend', position });
const read = (name: string, revision: string) => ({
  configuration: { project: name, store: 'results' },
  snapshot: {
    project_id: 'reach', revision, presentation_revision: 'p', presentation: null, presentation_error: null, file_revisions: [],
    project: { steps: {}, documents: {} },
  },
  cursor: at(0),
} as unknown as StudioProjectOpened & StudioProjectDocument);
const changed = (before: string, revision: string, kind: 'declaration' | 'document'): StudioProjectDocumentsChanged => ({
  project_id: 'reach', before, revision, presentation_revision: 'p', files: [{ kind, id: kind }] as StudioProjectDocumentsChanged['files'],
});
const replaced = () => new ApiRequestError('http', '/reach', 'Replaced', { status: 422, refusals: [{ code: 'project_folder_replaced' }] });

const windowAction = vi.fn(async () => {});
const told = () => windowAction.mock.calls.splice(0).map(([action]: unknown[]) => action);
const moved = { kind: 'representedDocument' };
let session: ReturnType<typeof bindProjectEditor>;

function send(data: StudioJobMessage) {
  port.onmessage!({ data });
}

beforeEach(() => {
  vi.stubGlobal('__FEEDBAX_STUDIO_MENU__', { publish: async () => {}, windowAction });
  vi.mocked(readProjectFolder).mockReset();
  session = bindProjectEditor(read('first', 'a'));
});

afterEach(() => {
  session.close();
  windowAction.mockClear();
  vi.unstubAllGlobals();
});

// Catches a title bar that keeps the old file until unsaved edits are settled, or one that is asked for at each edit.
it('tells the native host of a declaration change as it arrives, before the project is read', async () => {
  vi.mocked(readProjectFolder).mockReturnValue(new Promise(() => {}));
  send({ type: 'documents', change: changed('a', 'b', 'declaration'), frame: at(1) });
  expect(told()).toEqual([moved]);
  send({ type: 'documents', change: changed('b', 'c', 'document'), frame: at(2) });
  expect(told()).toEqual([]);
});

// Catches a folder that stopped or began to be readable with the title bar left as it was, and one change told twice.
it('tells the native host once each time the folder becomes unreadable or readable', async () => {
  vi.mocked(readProjectFolder).mockRejectedValue(replaced());
  send({ type: 'project-read-again', change: { project_id: 'reach' } });
  await vi.waitFor(() => expect(readProjectFolder).toHaveBeenCalledTimes(1));
  await expect(session.editor.readAgain()).rejects.toThrow();
  expect(told()).toEqual([moved]);

  vi.mocked(readProjectFolder).mockResolvedValue(read('first', 'a'));
  await session.editor.readAgain();
  expect(told()).toEqual([moved]);
  await session.editor.readAgain();
  expect(told()).toEqual([]);

  vi.mocked(readProjectFolder).mockRejectedValue(new ApiRequestError('network', '/reach', 'Service unreachable'));
  await expect(session.editor.readAgain()).rejects.toThrow();
  expect(told()).toEqual([]);
  vi.mocked(readProjectFolder).mockRejectedValue(replaced());
  await expect(session.editor.readAgain()).rejects.toThrow();
  expect(told()).toEqual([moved]);
});

// Catches a rename made while the stream was lost, which no event tells of.
it('tells the native host when the stream lost its place', async () => {
  vi.mocked(readProjectFolder).mockResolvedValue(read('second', 'b'));
  send({ type: 'read-again' });
  await vi.waitFor(() => expect(session.editor.getSnapshot().saved.revision).toBe('b'));
  expect(told()).toEqual([moved]);
});
