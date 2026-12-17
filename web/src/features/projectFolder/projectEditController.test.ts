import { afterEach, expect, it, vi } from 'vitest';
import { ApiRequestError } from '@/api/request';
import type {
  AuthoredFileAddress, ProjectValueEdit, StudioCursor, StudioProjectDocumentsChanged, StudioProjectFilePatch, StudioProjectMembers, StudioProjectOpened, StudioProjectSnapshot,
  StudioSavedTrainRuns,
} from '@/generated/studioContracts';
import { addressKey, applyAuthoredEdits, declarationAddress, presentationAddress } from './authoredEdits';
import { ProjectEditConflictError, ProjectEditController, type ProjectEditTransport, type StoredEdit } from './projectEditController';
import { createCheckpointTrain } from './createCheckpointTrain';
import { createSynthesize, createTrain } from './createModelStep';
import { projectWindowPlan } from './projectWindowPlan';
import { savedRunId } from './planShares';
import { documentPayload } from './documentPayload';
import { modelDocumentSchemaId, objectiveDocumentSchemaId, taskDocumentSchemaId } from '@/generated/studioContracts';


const conflict = (path: string, message: string) => new ApiRequestError('http', path, message, {
  status: 409, refusals: [{ code: 'revision_changed', current: 'a'.repeat(64), resource: 'project' }],
});
const refusal = (path: string, message: string) => new ApiRequestError('http', path, message, {
  status: 422, refusals: [{ code: 'value_above_maximum', maximum: 1 }],
});
const model: AuthoredFileAddress = { kind: 'document', id: 'model' };
const task: AuthoredFileAddress = { kind: 'document', id: 'task' };
const hex = (number: number) => number.toString(16).padStart(64, '0');
const encoded = (value: unknown) => btoa(JSON.stringify(value));
const value = (number: number): ProjectValueEdit => ({ op: 'replace', path: '/payload/value', value: number });
const initial: StudioProjectSnapshot = {
  variant_names: {},
  report_values: {},
  project_id: 'reach',
  revision: hex(1),
  presentation_revision: hex(2),
  presentation: null,
  declaration: { revision: hex(3), authored_revision: hex(3) },
  file_revisions: [
    { address: model, revision: hex(4) },
    { address: task, revision: hex(5) },
  ],
  project: { documents: {
    model: { schema: 'graph', label: 'Model', payload: { value: 1 } },
    task: { schema: 'task', label: 'Task', payload: { value: 1 } },
  }, sweep: null },
};

const initialBytes: readonly (readonly [string, string])[] = [
  [hex(3), encoded({})],
  [hex(4), encoded({ schema: 'graph', label: 'Model', payload: { value: 1 } })],
  [hex(5), encoded({ schema: 'task', label: 'Task', payload: { value: 1 } })],
];

/** The Service's members of `files` in `snapshot`, as a save or a members read replies. */
function membersOf(snapshot: StudioProjectSnapshot, files: readonly AuthoredFileAddress[], position: number): StudioProjectMembers {
  const named = new Set(files.map(addressKey));
  const of = <T>(kind: string, members: Record<string, T> | undefined) => Object.fromEntries(
    files.filter((file) => file.kind === kind).map(({ id }) => [id, members?.[id] ?? null]),
  );
  const documents = of('document', snapshot.project.documents);
  return {
    project_id: snapshot.project_id, revision: snapshot.revision, presentation_revision: snapshot.presentation_revision,
    cursor: { instance: 'service', position }, files: [...files],
    documents, steps: of('step', snapshot.project.steps), sweep: snapshot.project.sweep ?? null,
    file_revisions: snapshot.file_revisions.filter(({ address }) => named.has(addressKey(address))),
    declaration: snapshot.declaration!, settings: snapshot.settings ?? {},
    recomposed: Object.keys(documents), composed: {}, report_values: {}, problems: {},
    variant_names: snapshot.variant_names, presentation: snapshot.presentation, presentation_error: snapshot.presentation_error ?? null,
  };
}

function fixture(settleMs = 400, start = initial) {
  let current = start;
  let name = 'reach';
  let sequence = 100;
  /** The Service's store of file bytes, by revision. */
  const held = new Map<string, string>(initialBytes);
  const digests = new Map(initialBytes.map(([revision, data]) => [data, revision]));
  /** The revision of `data`, a function of its bytes as sha256 is, which the Service then holds. */
  function fileDigest(data: string) {
    const revision = digests.get(data) ?? hex(sequence++);
    digests.set(data, revision);
    held.set(revision, data);
    return revision;
  }
  /** Empties the Service's store, keeping only the files of the current snapshot, as a restart's first read does. */
  const forget = () => {
    const kept = new Set([current.declaration?.revision, ...current.file_revisions.map(({ revision }) => revision)]);
    for (const revision of held.keys()) if (!kept.has(revision)) held.delete(revision);
  };
  const readFiles = vi.fn<ProjectEditTransport['readFiles']>(async (_id, body) => {
    const missing = body.files.filter(({ revision }) => !held.has(revision)).map(({ address }) => address);
    if (missing.length) return { code: 'file_revision_unavailable', addresses: missing };
    return { files: body.files.map((file) => ({ ...file, data: held.get(file.revision)! })) };
  });
  const document = (): StudioProjectOpened => ({
    configuration: { project: name, store: 'results' }, snapshot: current, cursor: { instance: 'service', position: sequence },
  });
  const external = (address: AuthoredFileAddress, edits: readonly ProjectValueEdit[], indent?: number) => {
    if (address.kind === 'declaration') {
      const { project } = applyAuthoredEdits({ ...current.project, settings: current.settings }, address, edits);
      current = { ...current, settings: project.settings, revision: hex(sequence++) };
      return current;
    }
    if (address.kind === 'presentation') {
      const { project } = applyAuthoredEdits({ ...current.project, presentation: current.presentation }, address, edits);
      current = { ...current, presentation: project.presentation ?? null, presentation_revision: hex(sequence++) };
      return current;
    }
    const { project } = applyAuthoredEdits(current.project, address, edits);
    const data = btoa(JSON.stringify(project.documents?.[address.id], null, indent));
    current = {
      ...current,
      project,
      revision: hex(sequence++),
      file_revisions: current.file_revisions.map((entry) => addressKey(entry.address) === addressKey(address)
        ? { ...entry, revision: fileDigest(data) } : entry),
    };
    return current;
  };
  const write = vi.fn<ProjectEditTransport['write']>(async (_id, body) => {
    if (body.revision !== current.revision) throw conflict('/api/projects/reach', 'Changed');
    const files = 'files' in body ? body.files : [body];
    if (files.some(({ address }) => address.kind === 'presentation') &&
        body.presentation_revision !== current.presentation_revision) {
      throw conflict('/api/projects/reach', 'Presentation changed');
    }
    for (const creation of 'files' in body ? body.created ?? [] : []) {
      const address = { kind: 'document' as const, id: creation.id };
      const data = btoa(JSON.stringify(creation.document));
      const documents = { ...current.project.documents, [creation.id]: creation.document };
      current = {
        ...current, project: { ...current.project, documents },
        file_revisions: [...current.file_revisions, { address, revision: fileDigest(data) }],
      };
    }
    for (const { address, patches } of files) external(address, patches);
    return membersOf(current, [
      ...('files' in body ? body.created ?? [] : []).map(({ id }) => ({ kind: 'document' as const, id })),
      ...files.map(({ address }) => address),
    ], sequence);
  });
  const readMembers = vi.fn<ProjectEditTransport['readMembers']>(async (_id, body) => {
    if (body.revision !== current.revision) throw new ApiRequestError('http', '/api/projects/reach/op/readProjectMembers', 'Changed', { status: 409 });
    return membersOf(current, body.files, sequence);
  });
  const replay = vi.fn<ProjectEditTransport['replay']>(async (_id, body) => {
    if (body.revision !== current.revision) throw conflict('/api/projects/reach/op/replayProject', 'Changed');
    const documents = { ...current.project.documents };
    const revisions = new Map(current.file_revisions.map((file) => [addressKey(file.address), file]));
    for (const { address, before, after } of body.files) {
      if (address.kind !== 'document') throw new Error('Expected a document in the fixture');
      const key = addressKey(address);
      if (before !== (revisions.get(key)?.revision ?? null)) throw new Error('Wrong file preimage');
      if (after === null) {
        delete documents[address.id];
        revisions.delete(key);
      } else {
        documents[address.id] = JSON.parse(atob(after));
        revisions.set(key, { address, revision: fileDigest(after) });
      }
    }
    current = { ...current, project: { ...current.project, documents }, revision: hex(sequence++), file_revisions: [...revisions.values()] };
    if (body.presentation) {
      if (body.presentation.before !== current.presentation_revision) throw new Error('Wrong presentation preimage');
      current = { ...current, presentation: body.presentation.after, presentation_revision: hex(sequence++) };
    }
    return membersOf(current, [
      ...body.files.map(({ address }) => address as AuthoredFileAddress),
      ...(body.presentation ? [{ kind: 'presentation', id: 'presentation' } as const] : []),
    ], sequence);
  });
  const externalRename = (next: string) => {
    name = next;
    current = { ...current, revision: hex(sequence++) };
    return document();
  };
  const read = vi.fn<ProjectEditTransport['read']>(async () => document());
  const rename = vi.fn<ProjectEditTransport['rename']>(async (_id, body) => {
    if (body.revision !== current.revision) throw conflict('/api/projects/reach/op/renameProject', 'Changed');
    externalRename(body.name);
    return { ...membersOf(current, [{ kind: 'declaration', id: 'declaration' }], sequence), name: body.name };
  });
  const create = vi.fn<ProjectEditTransport['create']>(async (_id, body) => {
    if (body.revision !== current.revision) throw conflict('/api/projects/reach/op/createProjectFiles', 'Changed');
    for (const file of body.files) {
      if (file.kind !== 'document') throw new Error('The fake transport creates documents only');
      const data = btoa(JSON.stringify(file.document));
      current = {
        ...current, revision: hex(sequence++),
        project: { ...current.project, documents: { ...current.project.documents, [file.id]: file.document } },
        file_revisions: [...current.file_revisions, { address: { kind: 'document', id: file.id }, revision: fileDigest(data) }],
      };
    }
    return membersOf(current, body.files.map(({ id }) => ({ kind: 'document', id }) as const), sequence);
  });
  const memberCommand = vi.fn<NonNullable<ProjectEditTransport['memberCommand']>>(async (_id, body) => {
    if (body.revision !== current.revision) throw conflict('/api/projects/reach/op/commandProjectMember', 'Changed');
    const { member: from, kind } = body.command;
    if (kind === 'detach') throw new Error('The fake transport does not detach');
    const to = (kind === 'duplicate' ? body.command.name : undefined) ?? `${from}-2`;
    const source = current.file_revisions.find(({ address }) => address.kind === 'document' && address.id === from)!;
    const { [from]: moved } = current.project.documents ?? {};
    const shown = current.presentation?.documents ?? {};
    current = {
      ...current,
      revision: hex(sequence++),
      presentation_revision: hex(sequence++),
      project: { ...current.project, documents: { ...current.project.documents, [to]: moved } },
      presentation: { ...current.presentation, documents: { ...shown, [to]: shown[from] } },
      file_revisions: [
        ...current.file_revisions,
        { ...source, address: { kind: 'document', id: to } },
      ],
    };
    return {
      member: to,
      members: membersOf(current, [{ kind: 'document', id: to }, { kind: 'presentation', id: 'presentation' }], sequence),
    };
  });
  /** The Service's name for a new member, which a creating gesture writes as given. */
  const nameMember = vi.fn<NonNullable<ProjectEditTransport['nameMember']>>(async (_id, { member }) => {
    const kind = member.kind === 'document' ? member.schema_id.split('.').filter((part) => !/^v[0-9]+$/.test(part)).pop()! : member.kind === 'step' ? member.step : member.family;
    return { id: `named-${kind}`, label: `Named ${kind}` };
  });
  const editModel = vi.fn<NonNullable<ProjectEditTransport['editModel']>>(async () => {
    throw new Error('The fake transport has no Model commands');
  });
  const editor = new ProjectEditController(
    document(), { read, readMembers, readFiles, write, replay, rename, create, memberCommand, nameMember, editModel }, settleMs,
  );
  return {
    editor, write, replay, read, readMembers, readFiles,
    /** The Service's reply naming `files` of `snapshot`, at its cursor now. */
    members: (snapshot: StudioProjectSnapshot, files: readonly AuthoredFileAddress[]) => membersOf(snapshot, files, sequence), editModel, rename, create, memberCommand, external, externalRename, forget,
    /** Stores `data` in the Service's store and gives its revision. */
    bytes: fileDigest,
    current: () => current, restore: (snapshot: StudioProjectSnapshot) => { current = snapshot; },
  };
}

afterEach(() => vi.useRealTimers());

it('writes project settings and Undo through the authored PATCH queue', async () => {
  const { editor, write, replay } = fixture();
  const change = editor.edit(declarationAddress, 'Keep superseded runs', [
    { op: 'add', path: '/settings/keep_superseded', value: 7 },
  ]);
  expect(editor.getSnapshot().configuration.settings).toEqual({ keep_superseded: 7 });
  await editor.flush();
  await expect(change).resolves.toEqual({ status: 'saved' });
  expect(editor.getSnapshot().configuration.settings).toEqual({ keep_superseded: 7 });

  editor.undo();
  await editor.flush();
  expect(editor.getSnapshot().configuration.settings).toEqual({});
  expect(write).toHaveBeenCalledTimes(2);
  expect(write.mock.calls[1][1]).toMatchObject({
    address: declarationAddress, patches: [{ op: 'remove', path: '/settings/keep_superseded' }],
  });
  expect(replay).not.toHaveBeenCalled();
  editor.dispose();
});

// Catches: a gesture's edit written though its removal was refused, or written against another revision than the one
// its files were made from.
it('makes a gesture\'s edit only when its removal is confirmed, against the revision it was reviewed at', async () => {
  const { editor, write } = fixture();
  const files = [{ address: model, patches: [value(2)] }];
  const asked: string[] = [];
  const confirm = (answer: boolean) => async (_: unknown, revision: string) => { asked.push(revision); return answer; };
  await expect(editor.perform({ name: 'Refused', files, confirm: confirm(false) })).resolves.toBe(false);
  expect(write).not.toHaveBeenCalled();
  await expect(editor.perform({ name: 'Made', files, confirm: confirm(true) })).resolves.toBe(true);
  expect(write).toHaveBeenCalledTimes(1);
  expect(editor.getSnapshot().saved.project.documents?.model).toMatchObject({ payload: { value: 2 } });
  expect(asked).toEqual([initial.revision, initial.revision]);
  await expect(editor.perform({ name: 'Nothing', prepare: async () => undefined })).resolves.toBe(false);
  editor.dispose();
});

it('binds the first compatible documents by name, scaffolds only the missing types and names the Train freely', async () => {
  const { editor } = fixture(400, {
    ...initial,
    project: { steps: { train: {} as never }, documents: {
      model: { schema: modelDocumentSchemaId, label: 'Model', payload: {} },
      task: { schema: 'feedbax.spec.python_task', label: 'Task', payload: {} },
      objective: { schema: 'feedbax.report_document.v1', label: 'Objective', payload: {} },
      'a-model': { schema: modelDocumentSchemaId, label: 'A model', payload: {} },
      'a-task': { schema: taskDocumentSchemaId, label: 'A task', payload: {} },
    } },
  });
  const create = vi.spyOn(editor, 'createFiles').mockResolvedValue(initial);
  await expect(createTrain(editor, hex(99))).rejects.toBeInstanceOf(ProjectEditConflictError);
  expect(create).not.toHaveBeenCalled();

  await createTrain(editor, initial.revision);
  expect(create).toHaveBeenCalledWith('New Step', [
    { kind: 'document', id: 'named-objective_document', document: {
      schema: objectiveDocumentSchemaId, label: 'Named objective_document', payload: { id: 'objective' },
    } },
    { kind: 'document', id: 'named-training_document', document: expect.objectContaining({ schema: 'feedbax.spec.training_document' }) },
    expect.objectContaining({ kind: 'step', id: 'named-train', step: expect.objectContaining({
      label: 'Named train',
      base: { inline: expect.objectContaining({ trial_documents: {
        model: { document: 'a-model' }, task: { document: 'a-task' },
        objective: { document: 'named-objective_document' },
      }, settings: { document: 'named-training_document', pointer: '/settings' } }) },
    }) }),
  ], initial.revision);
  editor.dispose();
});

it('creates a Synthesize step whose payload names its documents and method, with no training document', async () => {
  const { editor } = fixture(400, {
    ...initial,
    project: { steps: { synthesize: {} as never }, documents: {
      'a-model': { schema: modelDocumentSchemaId, label: 'A model', payload: {} },
      'a-task': { schema: 'feedbax.spec.python_task', label: 'A task', payload: {} },
      'an-objective': { schema: objectiveDocumentSchemaId, label: 'An objective', payload: {} },
    } },
  });
  const create = vi.spyOn(editor, 'createFiles').mockResolvedValue(initial);
  await createSynthesize(editor, initial.revision, 'feedbax.constant_parameters');
  expect(create).toHaveBeenCalledWith('New Step', [{ kind: 'step', id: 'named-synthesize', step: {
    kind: 'synthesize', label: 'Named synthesize', base: { inline: {
      model: { document: 'a-model' }, task: { document: 'a-task' }, objective: { document: 'an-objective' },
      method: 'feedbax.constant_parameters',
    } },
  } }], initial.revision);
  editor.dispose();
});

it('records the server’s document bytes when batch creation succeeds but loses its response', async () => {
  const { editor, create, replay, restore, current, bytes } = fixture();
  const authored = { schema: modelDocumentSchemaId, payload: { interior: {} }, label: 'Model' };
  const stored = { schema: authored.schema, label: authored.label, payload: authored.payload };
  const address = { kind: 'document', id: 'blank-model' } as const;
  const data = btoa(JSON.stringify(stored, null, 2) + '\n');
  create.mockImplementationOnce(async () => {
    restore({
      ...initial, revision: hex(53),
      project: { ...initial.project, documents: { ...initial.project.documents, [address.id]: stored } },
      file_revisions: [...initial.file_revisions, { address, revision: bytes(data) }],
    });
    throw new ApiRequestError('network', '/api/projects/reach/op/createProjectFiles', 'Response lost');
  });
  const file = { ...address, document: authored };
  await editor.createFiles('New Model', [file], initial.revision);
  expect(create.mock.calls[0][1]).toEqual({ revision: initial.revision, files: [file] });
  expect(editor.getSnapshot().undoName).toBe('New Model');
  expect(replay).not.toHaveBeenCalled();

  await editor.undo();
  expect(current().project.documents?.[address.id]).toBeUndefined();
  await editor.redo();
  expect(current().file_revisions.find((entry) => entry.address.id === address.id)?.revision).toBe(bytes(data));
  editor.dispose();
});

it('acknowledges every file of a scoped edit after a lost response and undoes it together', async () => {
  const { editor, external, write, current } = fixture();
  write.mockImplementationOnce(async (_id, body) => {
    if (!('files' in body)) throw new Error('Expected the whole gesture');
    for (const { address, patches } of body.files) external(address, patches);
    throw new ApiRequestError('network', '/api/projects/reach', 'Response lost');
  });
  editor.editFiles('Mass', [
    { address: model, patches: [value(2)] },
    { address: task, patches: [value(2)] },
  ], { reviewedRevision: initial.revision });
  const revision = await editor.flush();
  expect(revision).toBe(current().revision);
  expect(editor.getSnapshot().undoName).toBe('Mass');
  expect(write).toHaveBeenCalledTimes(1);
  editor.undo();
  await editor.flush();
  expect(write).toHaveBeenCalledTimes(2);
  expect(write.mock.calls[1][1]).toMatchObject({ files: expect.arrayContaining([
    { address: model, patches: [value(1)] },
    { address: task, patches: [value(1)] },
  ]) });
  expect(current().project).toEqual(initial.project);
  editor.dispose();
});

it('undoes and redoes placement while preserving a later fold', async () => {
  const start = { ...initial, presentation: {} };
  const { editor, write, external, current } = fixture(400, start);
  const positions = { model: { gru: { x: 8, y: -9 } } };
  write.mockImplementationOnce(async (_id, body) => {
    if (!('files' in body)) throw new Error('Expected one combined save');
    expect(body.presentation_revision).toBe(start.presentation_revision);
    for (const { address, patches } of body.files) external(address, patches);
    throw new ApiRequestError('network', '/api/projects/reach', 'Response lost');
  });
  editor.editFiles('Add Component', [
    { address: model, patches: [value(2)] },
    { address: presentationAddress, patches: [{
      op: 'add', path: '/steps', value: { fit: { model_positions: positions } },
    }] },
  ], { reviewedRevision: start.revision, reviewedPresentationRevision: start.presentation_revision });
  await editor.flush();
  expect(current().presentation).toEqual({ steps: { fit: { model_positions: positions } } });
  external(presentationAddress, [{ op: 'add', path: '/steps/fit/sweep_order', value: ['seed'] }]);
  await editor.flush();
  editor.undo();
  await editor.flush();
  expect(current().project).toEqual(start.project);
  expect(current().presentation).toEqual({ steps: { fit: { sweep_order: ['seed'] } } });
  editor.redo();
  await editor.flush();
  expect(current().presentation).toEqual({ steps: { fit: { model_positions: positions, sweep_order: ['seed'] } } });
  editor.dispose();
});

// Catches a successful create refused because the Service stored the file canonically, without the defaults sent.
it('acknowledges a created file the Service stores without the defaults the request spelled out', async () => {
  const { editor, create, restore, bytes } = fixture();
  const address = { kind: 'document', id: 'reach-task' } as const;
  const authored = { schema: 'feedbax.spec.task', label: 'Task', payload: { epochs: [], links: [] } };
  const stored = { schema: authored.schema, label: authored.label, payload: { epochs: [] } };
  create.mockImplementationOnce(async () => {
    const snapshot = {
      ...initial, revision: hex(61),
      project: { ...initial.project, documents: { ...initial.project.documents, [address.id]: stored } },
      file_revisions: [...initial.file_revisions, { address, revision: bytes(btoa(JSON.stringify(stored))) }],
    };
    restore(snapshot);
    return membersOf(snapshot, [address], 0);
  });
  await editor.createFiles('New Task', [{ ...address, document: authored }], initial.revision);
  expect(editor.getSnapshot().saved.project.documents?.[address.id]).toEqual(stored);
  expect(editor.getSnapshot().undoName).toBe('New Task');
  editor.dispose();
});

it('does not attribute a preexisting identical file to a failed create', async () => {
  const { editor, create } = fixture();
  create.mockRejectedValueOnce(new ApiRequestError('network', '/api/projects/reach/op/createProjectFiles', 'Offline'));
  await expect(editor.createFiles('New Model', [{
    kind: 'document', id: 'model', document: { schema: 'graph', label: 'Model', payload: { value: 1 } },
  }], initial.revision)).rejects.toMatchObject({ kind: 'network' });
  expect(create).toHaveBeenCalledTimes(1);
  expect(editor.getSnapshot().saved.revision).toBe(initial.revision);
  editor.dispose();
});

it('does not widen a selected Train row to an unselected variant', async () => {
  const { editor, create } = fixture();
  const variants = ['baseline', 'compare'];
  const rows = variants.map((variant) => ({
    key: { variant, step: 'train', row: 'seed=a' },
    name: 'Replicate A', label: 'Replicate A', request_id: variant,
    attempts: [], status: 'not_run' as const,
    reason: null, result: null, previous: null, change: null,
  }));
  const projection: StudioSavedTrainRuns = {
    revision: initial.revision, host_answered: true,
    rows,
    window_map: {
      variants: variants.map((id) => ({ id, label: id.toUpperCase() })),
      steps: variants.map((variant) => ({
        variant, step_id: 'train', label: 'Train', kind: 'train', inputs: [],
        document_ids: {}, status_counts: { not_run: 1 },
      })),
      rows: rows.map(({ key, name, label, status }) => ({
        key, name, label, status, on_run: 'submit', coordinates: { seed: { value_id: 'a', label: 'Replicate A', value: 1, axis_value: 'a' } },
      })),
      edges: [],
      problems: [],
    },
  };
  const project = { steps: { train: { kind: 'train' as const, label: 'Train', base: { inline: {} } } } };
  const names = { documents: {}, steps: { train: 'Train' } };
  await expect(createCheckpointTrain(editor, {
    stepId: 'train', selection: { kind: 'rows', stepId: 'train', runIds: [savedRunId(rows[1].key)] },
  }, projectWindowPlan(project, { baseline: names, compare: names }, projection, 'compare'), projection)).rejects.toBeInstanceOf(ProjectEditConflictError);
  expect(create).not.toHaveBeenCalled();
  editor.dispose();
});

it('advances a delayed metadata observation without discarding an edit typed during Open', async () => {
  const { editor, read, write, externalRename } = fixture();
  const renamed = externalRename('outside-name');
  let finish!: (document: StudioProjectOpened) => void;
  read.mockImplementationOnce(() => new Promise((resolve) => { finish = resolve; }));
  const flushed = editor.flush();
  await vi.waitFor(() => expect(read).toHaveBeenCalledTimes(1));
  editor.edit(model, 'Model value', [value(2)]);
  finish(renamed);

  await flushed;
  expect(write.mock.calls[0][1].revision).toBe(renamed.snapshot.revision);
  expect(editor.getSnapshot()).toMatchObject({
    configuration: { project: 'outside-name' }, outside: null, pending: 0, undoName: 'Model value',
  });
  editor.dispose();
});

it('takes the project a Rename replies with without reading it', async () => {
  const { editor, read, rename, current } = fixture();
  await editor.rename('my-name');
  expect(rename).toHaveBeenCalledTimes(1);
  read.mockClear();
  expect(editor.getSnapshot().configuration.project).toBe('my-name');
  expect(editor.getSnapshot().saved.revision).toBe(current().revision);
  expect(read).not.toHaveBeenCalled();
  editor.dispose();
});

// Catches: a presentation save that ran ahead of an outside change takes the project's newer revision with only the
// presentation's members, or reads the whole project to catch up, and hides the change from the stream.
it('takes only the presentation of a save reply, and the revision a later change names with its own members', async () => {
  const { editor, external, read, readMembers, members } = fixture();
  const held = editor.getSnapshot().saved;
  const ahead = external(task, [value(4)]);
  const presentation = { groups: [{ name: 'Study' }] };
  const reply = {
    ...members({ ...ahead, presentation, presentation_revision: 'f'.repeat(64) }, [{ kind: 'presentation', id: 'presentation' }]),
    cursor: { instance: 'service', position: 500 },
  };
  await editor.presentationSaved(reply);
  expect(read).not.toHaveBeenCalled();
  expect(editor.getSnapshot().saved).toMatchObject({ revision: held.revision, presentation, project: held.project });

  editor.documentsChanged(...changeOf(held, ahead, task, 400));
  await vi.waitFor(() => expect(editor.getSnapshot().saved.revision).toBe(ahead.revision));
  expect(readMembers.mock.calls.map(([, body]) => body.files)).toEqual([[task]]);
  expect(read).not.toHaveBeenCalled();
  editor.dispose();
});

it('reports a Rename conflict after reading the current name and never retries the command', async () => {
  const { editor, rename, externalRename } = fixture();
  rename.mockImplementationOnce(async () => {
    externalRename('other-name');
    throw conflict('/api/projects/reach/op/renameProject', 'Changed');
  });
  await expect(editor.rename('my-name')).rejects.toMatchObject({ status: 409 });
  expect(editor.getSnapshot().configuration.project).toBe('other-name');
  expect(rename).toHaveBeenCalledTimes(1);
  editor.dispose();
});

it('coalesces settled edits per file and preserves one undo entry per gesture', async () => {
  vi.useFakeTimers();
  const { editor, write, current } = fixture();
  editor.edit(model, 'First value', [value(2)]);
  await vi.advanceTimersByTimeAsync(200);
  editor.edit(model, 'Second value', [value(3)]);
  await vi.advanceTimersByTimeAsync(399);
  expect(write).not.toHaveBeenCalled();
  await vi.advanceTimersByTimeAsync(1);
  expect(write).toHaveBeenCalledTimes(1);
  expect((write.mock.calls[0][1] as StudioProjectFilePatch).patches).toEqual([value(2), value(3)]);
  expect(editor.getSnapshot().saved.revision).toBe(current().revision);
  editor.undo();
  await editor.flush();
  expect((write.mock.calls[1][1] as StudioProjectFilePatch).patches).toEqual([value(2)]);
  expect(editor.getSnapshot().undoName).toBe('First value');
  expect(editor.getSnapshot().redoName).toBe('Second value');
  editor.redo();
  expect(await editor.flush()).toBe(current().revision);
  expect((write.mock.calls[2][1] as StudioProjectFilePatch).patches).toEqual([value(3)]);
  editor.dispose();
});

it('retains history for an unchanged file and offers both versions for dirty outside changes', async () => {
  const { editor, external, write } = fixture();
  editor.edit(model, 'Model value', [value(2)]);
  editor.edit(task, 'Task value', [value(3)]);
  await editor.flush();
  editor.observe(external(task, [value(4)]));
  await editor.flush();
  expect(editor.getSnapshot().undoName).toBe('Outside Change');
  editor.edit(task, 'New local value', [value(6)]);
  const outside = external(task, [value(5)]);
  editor.observe(outside);
  await expect(editor.flush()).rejects.toBeInstanceOf(ProjectEditConflictError);
  expect(editor.getSnapshot().outside?.revision).toBe(outside.revision);
  expect(editor.getSnapshot().pending).toBe(1);
  expect(write).toHaveBeenCalledTimes(2);
  await editor.keep('disk');
  expect(editor.getSnapshot().draft).toEqual(outside.project);
  expect(editor.getSnapshot().undoName).toBe('Model value');
  editor.dispose();
});

it('coalesces observed revisions across files and stops the burst at an undo or a user edit', async () => {
  const { editor, external, current, replay } = fixture();
  editor.edit(task, 'Local Task', [value(2)]);
  await editor.flush();
  editor.observe(external(task, [value(3)]));
  await editor.flush();
  editor.observe(external(model, [value(4)]));
  const outside = await editor.flush();
  expect(editor.getSnapshot().undoName).toBe('Outside Change');

  await editor.undo();
  const request = replay.mock.calls[0][1];
  expect(request.revision).toBe(outside);
  expect(request.files.map(({ address, after }) => [address.id, after]).sort()).toEqual([
    ['model', encoded({ schema: 'graph', label: 'Model', payload: { value: 1 } })],
    ['task', encoded({ schema: 'task', label: 'Task', payload: { value: 2 } })],
  ]);
  expect(editor.getSnapshot()).toMatchObject({ undoName: 'Local Task', redoName: 'Outside Change' });
  await editor.redo();
  expect(documentPayload(current().project.documents, undefined, 'task')).toEqual({ value: 3 });

  editor.edit(task, 'Second Local Task', [value(5)]);
  await editor.flush();
  editor.observe(external(task, [value(6)]));
  await editor.flush();
  await editor.undo();
  await editor.flush();
  expect(editor.getSnapshot()).toMatchObject({ undoName: 'Second Local Task', redoName: 'Outside Change' });
  expect(documentPayload(current().project.documents, undefined, 'task')).toEqual({ value: 5 });
  editor.dispose();
});

it('replays exact outside bytes after local Undo canonicalizes the same authored content', async () => {
  const { editor, external, current, replay } = fixture();
  const outside = external(task, [value(3)], 4);
  editor.observe(outside);
  await editor.flush();
  editor.edit(task, 'Local Task', [value(5)]);
  await editor.flush();
  editor.undo();
  await editor.flush();
  const canonical = current().file_revisions.find(({ address }) => address.id === task.id)!;
  expect(canonical.revision).not.toBe(outside.file_revisions.find(({ address }) => address.id === task.id)?.revision);

  await editor.undo();
  expect(replay.mock.calls[0][1].files[0].before).toBe(canonical.revision);
  expect(documentPayload(current().project.documents, undefined, 'task')).toEqual({ value: 1 });
  await editor.redo();
  expect(current().file_revisions.find(({ address }) => address.id === task.id)?.revision)
    .toBe(outside.file_revisions.find(({ address }) => address.id === task.id)?.revision);
  editor.dispose();
});

it('drops a net-zero outside burst and restores the prior redo branch', async () => {
  const { editor, external, write } = fixture();
  editor.edit(task, 'Local Task', [value(2)]);
  await editor.flush();
  editor.undo();
  await editor.flush();
  editor.observe(external(task, [value(3)]));
  await editor.flush();
  expect(editor.getSnapshot()).toMatchObject({ undoName: 'Outside Change', redoName: null });
  editor.observe(external(task, [value(1)]));
  await editor.flush();
  expect(editor.getSnapshot()).toMatchObject({ undoName: null, redoName: 'Local Task' });
  expect(write).toHaveBeenCalledTimes(2);
  editor.dispose();
});

it('moves a replay acknowledged by exact observed file digests after losing its response', async () => {
  const { editor, external, replay, current } = fixture();
  editor.observe(external(task, [value(3)]));
  await editor.flush();
  const perform = replay.getMockImplementation()!;
  replay.mockImplementationOnce(async (...args) => {
    await perform(...args);
    throw new ApiRequestError('network', '/api/projects/reach/op/replayProject', 'Response lost');
  });
  await editor.undo();
  expect(replay).toHaveBeenCalledTimes(1);
  expect(current().project).toEqual(initial.project);
  expect(editor.getSnapshot()).toMatchObject({ undoName: null, redoName: 'Outside Change' });
  await editor.redo();
  expect(documentPayload(current().project.documents, undefined, 'task')).toEqual({ value: 3 });
  editor.dispose();
});

it('rejects a stale outside replay and shows the newer observation', async () => {
  const { editor, external, replay, current } = fixture();
  editor.observe(external(task, [value(3)]));
  await editor.flush();
  external(task, [value(4)]);
  await expect(editor.undo()).rejects.toMatchObject({ status: 409 });
  expect(replay).toHaveBeenCalledTimes(1);
  expect(editor.getSnapshot()).toMatchObject({ saved: current(), pending: 0, undoName: 'Outside Change', redoName: null });
  expect(documentPayload(current().project.documents, undefined, 'task')).toEqual({ value: 4 });
  editor.dispose();
});

it('rebases kept edits over the latest revision and gives undo the outside value', async () => {
  const { editor, external, write } = fixture();
  editor.edit(model, 'Keep value', [value(2)]);
  const outside = external(model, [value(3)]);
  await expect(editor.flush()).rejects.toMatchObject({ status: 409 });
  expect(editor.getSnapshot().outside?.revision).toBe(outside.revision);
  await editor.keep('edits');
  expect(write.mock.calls[1][1]).toEqual({ address: model, revision: outside.revision, patches: [value(2)] });
  editor.undo();
  await editor.flush();
  expect((write.mock.calls[2][1] as StudioProjectFilePatch).patches).toEqual([value(3)]);
  editor.dispose();
});

it('checks a structural edit guard against outside dependencies on undo and Keep Edits', async () => {
  const validate = (_before: StudioProjectSnapshot['project'], after: StudioProjectSnapshot['project']) => {
    const payload = documentPayload(after.documents, undefined, 'task') as { value: number };
    if (payload.value !== 1) throw new Error('The task now depends on the existing model layout.');
  };
  const saved = fixture();
  saved.editor.edit(model, 'Change layout', [value(2)], validate);
  await saved.editor.flush();
  saved.editor.observe(saved.external(task, [value(5)]));
  await saved.editor.flush();
  expect(saved.editor.getSnapshot().undoName).toBe('Outside Change');
  await saved.editor.undo();
  await saved.editor.flush();
  expect(saved.editor.getSnapshot().undoName).toBe('Change layout');
  await saved.editor.redo();
  await saved.editor.flush();
  expect(saved.editor.getSnapshot()).toMatchObject({ pending: 0, undoName: 'Outside Change' });
  saved.editor.dispose();

  const pending = fixture();
  pending.editor.edit(model, 'Change layout', [value(2)], validate);
  const outside = pending.external(task, [value(5)]);
  await expect(pending.editor.flush()).rejects.toMatchObject({ status: 409 });
  await expect(pending.editor.keep('edits')).rejects.toThrow('depends on the existing model layout');
  expect(pending.editor.getSnapshot()).toMatchObject({ outside, pending: 1 });
  pending.editor.dispose();
});

it('returns a refused save to its gesture and keeps no project error', async () => {
  const { editor, write } = fixture();
  write.mockRejectedValueOnce(refusal('/api/projects/reach', 'Value 2 is out of range.'));
  editor.edit(model, 'Refused edit', [value(2)]);
  await expect(editor.flush()).rejects.toMatchObject({ status: 422 });
  const snapshot = editor.getSnapshot();
  expect(snapshot.error).toBeNull();
  expect(snapshot.pending).toBe(0);
  expect(documentPayload(snapshot.draft.documents, undefined, 'model')).toEqual({ value: 1 });
  editor.dispose();
});

it('delivers a timer-drained refusal to the gesture that queued the edit', async () => {
  const { editor, write } = fixture(10);
  const refused = refusal('/api/projects/reach', 'Value 2 is out of range.');
  write.mockRejectedValueOnce(refused);
  const settlement = await editor.edit(model, 'Refused edit', [value(2)]);
  expect(settlement).toEqual({ status: 'refused', error: refused });
  expect(editor.getSnapshot()).toMatchObject({ error: null, pending: 0 });
  editor.dispose();
});

it('retries a lost connection after a fresh read and flushes edits arriving during a write', async () => {
  const { editor, current, write, external, members } = fixture();
  write.mockRejectedValueOnce(new ApiRequestError('network', '/api/projects/reach', 'Offline'));
  editor.edit(model, 'Offline edit', [value(2)]);
  await expect(editor.flush()).rejects.toMatchObject({ kind: 'network' });
  void editor.readAgain();
  await vi.waitFor(() => expect(editor.getSnapshot().pending).toBe(0));

  let complete!: () => void;
  const waiting = new Promise<void>((resolve) => { complete = resolve; });
  write.mockImplementationOnce(async (_id, body) => {
    await waiting;
    if ('files' in body) throw new Error('Expected one file');
    const saved = external(body.address, body.patches);
    return members(saved, [body.address]);
  });
  editor.edit(model, 'Waiting edit', [value(3)]);
  const flushing = editor.flush();
  await vi.waitFor(() => expect(editor.getSnapshot().saving).toBe(true));
  editor.edit(task, 'Queued edit', [value(4)]);
  complete();
  expect(await flushing).toBe(current().revision);
  expect(write.mock.calls.map((call) => (call[1] as StudioProjectFilePatch).address.id)).toEqual(['model', 'model', 'model', 'task']);
  expect(editor.getSnapshot().pending).toBe(0);
  editor.dispose();
});

/** The stream's change of `address` from `before` to `after`, and the frame the stream gives it. */
const changeOf = (
  before: StudioProjectSnapshot, after: StudioProjectSnapshot, address: AuthoredFileAddress, position: number,
): [StudioProjectDocumentsChanged, StudioCursor] => [{
  project_id: after.project_id, before: before.revision, revision: after.revision,
  presentation_revision: after.presentation_revision, files: [address],
}, { instance: 'service', position }];

// Catches: a change on the stream read as the whole project, or its members merged into a revision they do not follow.
it('merges the members of the files a change names, and reads the whole project when the change does not follow', async () => {
  const { editor, external, read, readMembers, current } = fixture();
  const first = external(task, [value(4)]);
  editor.documentsChanged(...changeOf(initial, first, task, 200));
  await vi.waitFor(() => expect(editor.getSnapshot().saved.revision).toBe(first.revision));
  expect(readMembers.mock.calls.map(([, body]) => body.files)).toEqual([[task]]);
  expect(read).not.toHaveBeenCalled();
  expect(editor.getSnapshot().saved).toMatchObject({ project: first.project, file_revisions: first.file_revisions });
  expect(editor.getSnapshot().undoName).toBe('Outside Change');

  const skipped = external(model, [value(5)]);
  const latest = external(task, [value(6)]);
  editor.documentsChanged(...changeOf(skipped, latest, task, 202));
  await vi.waitFor(() => expect(read).toHaveBeenCalledOnce());
  expect(readMembers).toHaveBeenCalledOnce();
  expect(editor.getSnapshot().saved).toEqual(current());
  editor.dispose();
});

// Catches: the stream's echo of the window's own save read again, or taken as an outside change.
it('reads nothing for a change at or before the cursor of its own save', async () => {
  const { editor, external, read, readMembers } = fixture();
  const before = editor.getSnapshot().saved;
  editor.edit(model, 'Model value', [value(2)]);
  await editor.flush();
  const saved = editor.getSnapshot().saved;
  const reads = read.mock.calls.length;
  editor.documentsChanged(...changeOf(before, { ...saved, revision: 'f'.repeat(64) }, model, 0));
  editor.documentsChanged(...changeOf(before, saved, model, 10_000));
  const outside = external(task, [value(7)]);
  editor.documentsChanged(...changeOf(saved, outside, task, 10_001));
  await vi.waitFor(() => expect(editor.getSnapshot().saved.revision).toBe(outside.revision));
  expect(read).toHaveBeenCalledTimes(reads);
  expect(readMembers.mock.calls.map(([, body]) => body.files)).toEqual([[task]]);
  editor.dispose();
});

// Catches: a window that, once the stream told it of one change, never takes a change made while it had no connection.
it('takes a change made while the stream was away, after one the stream told of', async () => {
  const { editor, external } = fixture();
  const told = external(task, [value(7)]);
  editor.documentsChanged(...changeOf(initial, told, task, 10_000));
  await vi.waitFor(() => expect(editor.getSnapshot().saved.revision).toBe(told.revision));
  const untold = external(task, [value(8)]);
  await editor.readAgain();
  expect(editor.getSnapshot().saved.revision).toBe(untold.revision);
  editor.dispose();
});

it('gets a current saved revision for a clean flush before the next folder notice', async () => {
  const { editor, external, read, write } = fixture();
  const latest = external(model, [value(8)]);
  expect(await editor.flush()).toBe(latest.revision);
  expect(editor.getSnapshot().draft).toEqual(latest.project);
  expect(write).not.toHaveBeenCalled();
  read.mockRejectedValueOnce(new ApiRequestError('network', '/api/projects/reach', 'Offline'));
  await expect(editor.flush()).rejects.toMatchObject({ kind: 'network' });
  editor.dispose();
});

it('keeps an observed postimage after a lost save response without adding a second write or undo entry', async () => {
  const { editor, external, write, current } = fixture();
  write.mockImplementationOnce(async (_id, body) => {
    if ('files' in body) throw new Error('Expected one file');
    external(body.address, body.patches);
    throw new ApiRequestError('network', '/api/projects/reach', 'Response lost');
  });
  editor.edit(model, 'Add a field and update it', [
    { op: 'add', path: '/payload/added', value: { field: 1 } },
    { op: 'replace', path: '/payload/added/field', value: 2 },
  ]);
  await expect(editor.flush()).rejects.toMatchObject({ kind: 'network' });
  expect((write.mock.calls[0][1] as StudioProjectFilePatch).patches[0]).toMatchObject({ value: { field: 1 } });
  void editor.readAgain();
  await vi.waitFor(() => expect(editor.getSnapshot().outside?.revision).toBe(current().revision));
  await editor.keep('edits');
  expect(editor.getSnapshot()).toMatchObject({ draft: current().project, outside: null, pending: 0, undoName: null });
  expect(write).toHaveBeenCalledTimes(1);
  editor.dispose();
});

it('leaves a conflict open when an outside insertion moves an edited list element', async () => {
  const { editor, external, write, current } = fixture();
  editor.observe(external(model, [{ op: 'add', path: '/payload/items', value: ['a', 'b'] }]));
  await editor.flush();
  editor.edit(model, 'Change b', [{ op: 'replace', path: '/payload/items/1', value: 'B' }]);
  const outside = external(model, [{ op: 'add', path: '/payload/items/0', value: 'new' }]);
  await expect(editor.flush()).rejects.toMatchObject({ status: 409 });
  await expect(editor.keep('edits')).rejects.toThrow('changed outside Studio');
  expect(editor.getSnapshot()).toMatchObject({ outside, pending: 1 });
  expect(write).toHaveBeenCalledTimes(1);
  expect(current()).toBe(outside);
  editor.dispose();
});

it('resumes autosave when an outside revision returns to the saved bytes', async () => {
  vi.useFakeTimers();
  const { editor, external, restore, write } = fixture();
  editor.edit(model, 'Local value', [value(2)]);
  editor.observe(external(model, [value(3)]));
  await vi.advanceTimersByTimeAsync(0);
  expect(editor.getSnapshot().outside).not.toBeNull();
  restore(initial);
  editor.observe(initial);
  await vi.advanceTimersByTimeAsync(400);
  expect(editor.getSnapshot()).toMatchObject({ outside: null, pending: 0 });
  expect(write).toHaveBeenCalledTimes(1);
  editor.dispose();
});

it('undoes a document command and the step use that joined it as one entry', async () => {
  const shown = { documents: { task: { positions: { a: { x: 1, y: 2 } } } } };
  const { editor, current, replay } = fixture(400, { ...initial, presentation: shown });
  const before = current();
  const result = await editor.memberCommand('Duplicate Task', { kind: 'duplicate', family: 'documents', member: 'task' }, before,
    async ({ member }) => [{ address: model, patches: [{ op: 'replace', path: '/payload/value', value: member }] }]);
  expect(result.member).toBe('task-2');
  expect(documentPayload(current().project.documents, undefined, 'model')).toEqual({ value: 'task-2' });
  expect(editor.getSnapshot().undoName).toBe('Duplicate Task');

  const edited = current().file_revisions;
  await editor.undo();
  expect(replay).toHaveBeenCalledOnce();
  expect(current().file_revisions).toEqual(before.file_revisions);
  expect(current().project.documents).toEqual(before.project.documents);
  expect(current().presentation).toEqual(shown);
  expect(editor.getSnapshot()).toMatchObject({ undoName: null, redoName: 'Duplicate Task' });

  await editor.redo();
  expect(current().file_revisions).toEqual(edited);
  expect(Object.keys(current().project.documents ?? {}).sort()).toEqual(['model', 'task', 'task-2']);
  expect(current().presentation?.documents?.['task-2']).toEqual(shown.documents.task);
  editor.dispose();
});

it('undoes a narrowed edit, the document it creates and the patch that follows, as one entry', async () => {
  const { editor, current, write, replay } = fixture();
  const before = current();
  const edit: StoredEdit = {
    created: [{ kind: 'document', id: 'model-2', document: { schema: 'graph', label: 'Model 2', base: { document: 'model' }, differences: { '/value': { value: 2 } } } }],
    files: [{ address: task, patches: [value(7)] }],
  };
  const settled = await editor.storeEdit('Set Value', edit, { reviewedRevision: before.revision });
  expect(settled).toEqual({ status: 'saved' });
  expect(write).toHaveBeenCalledExactlyOnceWith(before.project_id, {
    ...edit, revision: before.revision, presentation_revision: before.presentation_revision,
  });
  expect(replay).not.toHaveBeenCalled();
  const edited = current().project.documents;
  const revisions = current().file_revisions;
  expect(Object.keys(edited ?? {}).sort()).toEqual(['model', 'model-2', 'task']);
  expect(editor.getSnapshot()).toMatchObject({ undoName: 'Set Value', redoName: null });

  await editor.undo();
  expect(current().project.documents).toEqual(before.project.documents);
  expect(current().file_revisions).toEqual(before.file_revisions);
  expect(editor.getSnapshot()).toMatchObject({ undoName: null, redoName: 'Set Value' });


  await editor.redo();
  expect(current().project.documents).toEqual(edited);
  expect(current().file_revisions).toEqual(revisions);
  editor.dispose();
});

const revisionOf = (snapshot: StudioProjectSnapshot, address: AuthoredFileAddress) =>
  snapshot.file_revisions.find((file) => addressKey(file.address) === addressKey(address))?.revision;

it('undoes and redoes a Model edit without a token to the exact bytes of every file it wrote', async () => {
  const { editor, editModel, external, current } = fixture();
  const before = current();
  editModel.mockImplementationOnce(async () => {
    external(model, [value(2)], 2);
    const snapshot = external(task, [value(3)], 2);
    return { result: { status: 'applied', members: membersOf(snapshot, [model, task], 0), changed: [], undo_token: null } };
  });
  await editor.editModel('Connect', 'model', { kind: 'remove', elements: [] } as never, before);
  const after = current().file_revisions;
  expect(editor.getSnapshot().undoName).toBe('Connect');

  await editor.undo();
  expect(current().file_revisions).toEqual(before.file_revisions);
  await editor.redo();
  expect(current().file_revisions).toEqual(after);
  editor.dispose();
});

it('undoes a created file and the writes that follow it as one entry, and redoes the exact bytes', async () => {
  const { editor, current } = fixture();
  const before = current();
  const address = { kind: 'document', id: 'objective' } as const;
  await editor.createFiles('New Objective', [{ ...address, document: { schema: 'objective', label: 'Objective', payload: { value: 1 } } }],
    before.revision, async () => [{ address, patches: [value(4)] }, { address: task, patches: [value(5)] }]);
  const after = current().file_revisions;
  expect(revisionOf(current(), address)).toBeDefined();

  await editor.undo();
  expect(current().file_revisions).toEqual(before.file_revisions);
  expect(editor.getSnapshot()).toMatchObject({ undoName: null, redoName: 'New Objective' });
  await editor.redo();
  expect(current().file_revisions).toEqual(after);
  editor.dispose();
});

it('undoes a burst of more than eight outside saves to the bytes before the burst, and redoes the last', async () => {
  const { editor, external, current } = fixture();
  for (let save = 2; save <= 11; save += 1) {
    editor.observe(external(task, [value(save)], save % 3));
    await editor.flush();
  }
  const after = current().file_revisions;
  expect(editor.getSnapshot()).toMatchObject({ undoName: 'Outside Change', redoName: null });

  await editor.undo();
  expect(current().file_revisions).toEqual(initial.file_revisions);
  expect(editor.getSnapshot().undoName).toBeNull();
  await editor.redo();
  expect(current().file_revisions).toEqual(after);
  editor.dispose();
});

it('adopts an outside change without an entry when its bytes are gone, and still undoes an edit on another file', async () => {
  const { editor, external, readFiles, forget, current } = fixture();
  editor.edit(model, 'Model value', [value(2)]);
  await editor.flush();
  const outside = external(task, [value(3)]);
  const serve = readFiles.getMockImplementation()!;
  readFiles.mockImplementationOnce(async (...args) => {
    forget();
    return serve(...args);
  });
  editor.observe(outside);
  await editor.flush();
  expect(editor.getSnapshot()).toMatchObject({ saved: outside, undoName: 'Model value' });

  await editor.undo();
  await editor.flush();
  expect(revisionOf(current(), model)).toBe(revisionOf(initial, model));
  expect(revisionOf(current(), task)).toBe(revisionOf(outside, task));
  editor.dispose();
});

it('keeps an edit typed while an outside change is being read, and offers both versions', async () => {
  const { editor, external, readFiles } = fixture();
  let release!: () => void;
  const held = new Promise<void>((resolve) => { release = resolve; });
  const serve = readFiles.getMockImplementation()!;
  readFiles.mockImplementationOnce(async (...args) => {
    await held;
    return serve(...args);
  });
  const outside = external(task, [value(3)]);
  editor.observe(outside);
  await vi.waitFor(() => expect(readFiles).toHaveBeenCalledOnce());
  editor.edit(task, 'Local Task', [value(4)]);
  release();
  await expect(editor.flush()).rejects.toBeInstanceOf(ProjectEditConflictError);
  expect(editor.getSnapshot()).toMatchObject({ outside, pending: 1 });
  expect(documentPayload(editor.getSnapshot().draft.documents, undefined, 'task')).toEqual({ value: 4 });
  editor.dispose();
});
