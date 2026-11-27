import { canonical, seed, stepOf, thaw } from './registry';

/** The ordinary Train step alone, with no trial documents bound, as New creates it before its documents exist. */
export const trainWithoutDocuments = seed('project-folder-controller-train-without-documents', {
  bases: () => [canonical('ordinary-files', '8')],
  files: ([ordinary]) => {
    const files = thaw(ordinary!);
    stepOf(files, 'train').base = { inline: {} };
    return files.filter((file) => file.id === 'train');
  },
});
