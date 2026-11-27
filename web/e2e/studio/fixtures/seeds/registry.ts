import type {
  AnalysisDocument, JsonValue, NamedFileCreation, SetDocument, StoredFigureDocument, StoredModelDocument,
  StoredObjectiveDocument, StoredTaskDocument,
} from '../../../../src/generated/studioContracts';
import {
  analysisDocumentSchemaId, figureDocumentSchemaId, modelDocumentSchemaId, objectiveDocumentSchemaId, setDocumentSchemaId,
  taskDocumentSchemaId,
} from '../../../../src/generated/studioContracts';

// Every file a browser spec creates is a Seed. A Seed comes from a Python seed action, which the seed gate
// (`tests/test_studio_browser_seeds.py`) runs, or from a seed registered here at module scope in `fixtures/seeds/*.ts`,
// which the gate builds through `scripts/dump-seeds.ts` for every sample. Nothing else can make one.

type DeepReadonly<T> = T extends (infer E)[] ? readonly DeepReadonly<E>[]
  : T extends object ? { readonly [K in keyof T]: DeepReadonly<T[K]> } : T;

declare const sealed: unique symbol;

/** A file a spec may create: a value the seed gate has checked. */
export type Seed = DeepReadonly<NamedFileCreation> & { readonly [sealed]: true };

/** A Python seed action: `ACTIONS[action]` of `module`, a `FileSeed`, called with `arguments`. */
export type PythonSeed = { readonly module: string; readonly action: string; readonly arguments: readonly string[] };

export const python = (module: string, action: string, ...arguments_: string[]): PythonSeed =>
  ({ module, action, arguments: arguments_ });

/** An action of the canonical Train fixture module. */
export const canonical = (action: string, ...arguments_: string[]) =>
  python('web.e2e.studio.fixtures.canonical_train', action, ...arguments_);

export const pythonSeedKey = ({ module, action, arguments: arguments_ }: PythonSeed) =>
  JSON.stringify([module, action, ...arguments_]);

type Resolve = (base: PythonSeed) => Promise<readonly Seed[]>;

type Recipe<A extends readonly unknown[]> = {
  /** The Python seeds the files are made from, given to `files` in order. */
  readonly bases?: (...arguments_: A) => readonly PythonSeed[];
  readonly files: (bases: readonly (readonly Seed[])[], ...arguments_: A) => readonly NamedFileCreation[];
  /** Arguments the seed gate builds the seed with, one for each form of file a spec's arguments give. */
  readonly samples?: readonly [A, ...A[]];
};

/** A seed with arguments names the samples the gate builds it with. */
type Sampled<A extends readonly unknown[]> = A extends readonly [] ? unknown : { readonly samples: readonly [A, ...A[]] };

type Sample = { readonly id: string; readonly bases: readonly PythonSeed[]; readonly files: (resolve: Resolve) => Promise<readonly Seed[]> };

const entries = new Map<string, () => readonly Sample[]>();

function sealedFiles(files: readonly NamedFileCreation[]): readonly Seed[] {
  const freeze = (value: unknown): void => {
    if (typeof value !== 'object' || value === null || Object.isFrozen(value)) return;
    Object.freeze(value);
    for (const member of Object.values(value)) freeze(member);
  };
  const copy = structuredClone(files);
  freeze(copy);
  return copy as readonly NamedFileCreation[] as readonly Seed[];
}

async function build<A extends readonly unknown[]>(recipe: Recipe<A>, resolve: Resolve, arguments_: A) {
  const bases = await Promise.all((recipe.bases?.(...arguments_) ?? []).map(resolve));
  return sealedFiles(recipe.files(bases, ...arguments_));
}

async function fromPython(base: PythonSeed): Promise<readonly Seed[]> {
  const { runProjectFixture } = await import('../canonicalTrain');
  return sealedFiles(JSON.parse(await runProjectFixture(base.module, base.action, ...base.arguments)));
}

/** The files a Python seed action returns. */
export const pythonSeeds = (module: string, action: string, ...arguments_: string[]) => fromPython(python(module, action, ...arguments_));

/** Registers a seed under `name`; call it at module scope in a `fixtures/seeds/*.ts` module. */
export function seed<A extends readonly unknown[] = []>(name: string, recipe: Recipe<A> & Sampled<NoInfer<A>>): (...arguments_: A) => Promise<readonly Seed[]> {
  if (entries.has(name)) throw new Error(`Two seeds are named ${name}`);
  const samples: readonly A[] = recipe.samples ?? [[] as readonly unknown[] as A];
  entries.set(name, () => samples.map((arguments_, index) => ({
    id: `${name} ${index}`,
    bases: recipe.bases?.(...arguments_) ?? [],
    files: (resolve: Resolve) => build(recipe, resolve, arguments_),
  })));
  return (...arguments_: A) => build(recipe, fromPython, arguments_);
}

/** Every registered seed's samples: each one's Python bases, and its files once `resolve` gives them. */
export function registered(): readonly Sample[] {
  return [...entries.values()].flatMap((samples) => samples());
}

/** Mutable copies of seeds, for a recipe that edits a Python seed's files. */
export function thaw(seeds: readonly Seed[]): NamedFileCreation[] {
  return structuredClone(seeds) as readonly NamedFileCreation[] as NamedFileCreation[];
}

type Payloads = {
  [modelDocumentSchemaId]: StoredModelDocument;
  [taskDocumentSchemaId]: StoredTaskDocument;
  [objectiveDocumentSchemaId]: StoredObjectiveDocument;
  [setDocumentSchemaId]: SetDocument;
  [analysisDocumentSchemaId]: AnalysisDocument;
  [figureDocumentSchemaId]: StoredFigureDocument;
};

/** A root document whose payload is typed by its schema. */
export function rootDocument<S extends keyof Payloads>(id: string, schema: S, label: string, payload: Payloads[S]): NamedFileCreation {
  return { kind: 'document', id, document: { schema, label, payload: payload as JsonValue } };
}

/** The payload of root document `id` among `files`, typed by its schema; edits change the file. */
export function payloadOf<S extends keyof Payloads>(files: readonly NamedFileCreation[], id: string, schema: S): Payloads[S] {
  const file = files.find((item) => item.id === id);
  if (file?.kind !== 'document' || !('payload' in file.document) || file.document.schema !== schema) {
    throw new Error(`The seed has no root ${schema} document ${id}`);
  }
  return file.document.payload as Payloads[S];
}

/** Step `id` among `files`; edits change the file. */
export function stepOf(files: readonly NamedFileCreation[], id: string) {
  const file = files.find((item) => item.id === id);
  if (file?.kind !== 'step') throw new Error(`The seed has no step ${id}`);
  return file.step;
}
