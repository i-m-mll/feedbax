import { loadedModelDocumentSchemaId, type LoadedModelDocument } from '../../../../src/generated/studioContracts';
import { seed } from './registry';

const digest = (character: string) => character.repeat(64);

/** The Loaded Model document `name` that importing a model file that fits Model `model` stores. */
export const loadedModelImported = seed<[name: string, model: string]>('loaded-model-imported', {
  files: (_, name, model) => {
    const payload: LoadedModelDocument = {
      model: { document: model },
      model_revision: { sha256: digest('a'), size_bytes: 1200 }, weights: { sha256: digest('b'), size_bytes: 800 },
      encoding_sha256: digest('c'),
    };
    return [{ kind: 'document', id: name, document: { schema: loadedModelDocumentSchemaId, label: 'Reach baseline', payload } }];
  },
  samples: [['reach-baseline', 'point-mass']],
});
