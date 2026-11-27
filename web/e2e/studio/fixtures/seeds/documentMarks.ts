import type { JsonValue, NamedFileCreation } from '../../../../src/generated/studioContracts';
import { modelDocumentSchemaId } from '../../../../src/generated/studioContracts';
import { canonical, python, seed, stepOf, thaw } from './registry';

// `train` and `sibling` read `point-mass` (the canonical `history-files`); each seed adds files after them.

type Evaluation = { readonly id: string; readonly subject: string; readonly label?: string; readonly model?: string };

/** An Evaluate step of `subject`; its label is authored, so a spec reads it as given. */
function evaluation({ id, subject, label = 'Check', model }: Evaluation): NamedFileCreation {
  return { kind: 'step', id, step: {
    kind: 'evaluate',
    label,
    base: { inline: {
      evaluation_type: 'feedbax.rollout',
      params: { seed: 731, trial_policy: 'paired', variation: [], trial_set: { kind: 'every_condition' } },
      ...(model ? { trial_documents: { model: { document: model } } } : {}),
    } },
    inputs: { subject: { step: subject, checkpoint: 'last' } },
  } };
}

/** Documents first, so a step that names a document added here is created after it. */
const documentsFirst = (files: readonly NamedFileCreation[]) =>
  [...files.filter(({ kind }) => kind === 'document'), ...files.filter(({ kind }) => kind === 'step')];

/** The inline settings of Train step `id` among `files`, for a seed that points them elsewhere. */
function inline(files: readonly NamedFileCreation[], id: string): Record<string, JsonValue> {
  const { base } = stepOf(files, id);
  if (!('inline' in base)) throw new Error(`Step ${id} is not inline`);
  return base.inline;
}

const history = () => [canonical('history-files')];

/** The history project with Evaluate steps `evaluations`. */
export const documentMarksProject = seed<[evaluations: readonly Evaluation[]]>('document-marks-project', {
  bases: history,
  files: ([files], evaluations) => [...thaw(files!), ...evaluations.map(evaluation)],
  samples: [[[]], [[{ id: 'check', subject: 'train' }, { id: 'check-2', subject: 'train', label: 'Check 2' }]]],
});

/** The history project and an Evaluate step `check` reading `point-mass-2`, a based Model of `point-mass` that changes nothing. */
export const documentMarksNarrowed = seed('document-marks-narrowed', {
  bases: history,
  files: ([files]) => documentsFirst([...thaw(files!),
    { kind: 'document', id: 'point-mass-2', document: { schema: modelDocumentSchemaId, label: 'Point mass 2', base: { document: 'point-mass' } } },
    evaluation({ id: 'check', subject: 'train', model: 'point-mass-2' }),
  ]),
});

/** The history project with `train` reading `point-mass-3`, based on `point-mass-2`, which adds a delay to a wire. */
export const documentMarksAttachment = seed('document-marks-attachment', {
  bases: history,
  files: ([base]) => {
    const files = thaw(base!);
    (inline(files, 'train').trial_documents as Record<string, JsonValue>).model = { document: 'point-mass-3' };
    return documentsFirst([...files,
      { kind: 'document', id: 'point-mass-2', document: {
        schema: modelDocumentSchemaId, label: 'Point mass 2', base: { document: 'point-mass' }, differences: {
          '/interior/wires/decode/attachments': { value: { lag: { kind: 'delay', delay: '1 st' } } },
        },
      } },
      { kind: 'document', id: 'point-mass-3', document: { schema: modelDocumentSchemaId, label: 'Point mass 3', base: { document: 'point-mass-2' } } },
    ]);
  },
});

const trainingKeys = ['method', 'settings', 'training_config'] as const;

/**
 * The history project with `train`'s Training settings in a Training document `training`, which `readers` read. With
 * `optimizer`, a based `training-2` changes the optimizer and `train` reads it instead.
 */
export const documentMarksTraining = seed<[readers: readonly string[], optimizer?: string]>('document-marks-training', {
  bases: history,
  files: ([base], readers, optimizer) => {
    const files = thaw(base!);
    const settings = inline(files, 'train');
    const documents: NamedFileCreation[] = [{ kind: 'document', id: 'training', document: {
      schema: 'feedbax.spec.training_document', label: 'Training',
      payload: Object.fromEntries(trainingKeys.map((key) => [key, settings[key]!])),
    } }];
    if (optimizer) documents.push({ kind: 'document', id: 'training-2', document: {
      schema: 'feedbax.spec.training_document', label: 'Training 2', base: { document: 'training' },
      differences: { '/settings/optimizer/type': { value: optimizer } },
    } });
    for (const reader of readers) {
      const read = inline(files, reader);
      for (const key of trainingKeys) read[key] = { document: optimizer ? 'training-2' : 'training', pointer: `/${key}` };
    }
    return [...documents, ...files];
  },
  samples: [[['train', 'sibling']], [['train'], 'adabelief']],
});

/** The history project with a third Train step `third`, like `sibling` with another seed. */
export const documentMarksThird = seed('document-marks-third', {
  bases: history,
  files: ([base]) => {
    const files = thaw(base!);
    const third = structuredClone(files.find(({ id }) => id === 'sibling')!);
    third.id = 'third';
    if (third.kind !== 'step') throw new Error('sibling is not a step');
    const read = inline([third], 'third');
    read.seed = 92;
    return [...files, third];
  },
});

/** The Evaluate authoring project without its own Evaluate step, and an Evaluate step `check` of `train`. */
export const documentMarksEvaluateTask = seed('document-marks-evaluate-task', {
  bases: () => [python('web.e2e.studio.fixtures.evaluate_authoring', 'files')],
  files: ([files]) => [...thaw(files!).filter(({ id }) => id !== 'conditions'), evaluation({ id: 'check', subject: 'train' })],
});

