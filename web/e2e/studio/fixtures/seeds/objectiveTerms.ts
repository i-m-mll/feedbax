import type { NamedFileCreation, StoredObjectiveDocument } from '../../../../src/generated/studioContracts';
import { objectiveDocumentSchemaId } from '../../../../src/generated/studioContracts';
import { payloadOf } from './registry';

/** The Objectives among `files`, typed; edits change the files. */
export const objectivesOf = (files: readonly NamedFileCreation[]): StoredObjectiveDocument[] => files
  .filter((file) => file.kind === 'document' && file.document.schema === objectiveDocumentSchemaId && 'payload' in file.document)
  .map((file) => payloadOf(files, file.id, objectiveDocumentSchemaId));

/** The only Objective among `files`. */
export function objectiveOf(files: readonly NamedFileCreation[]) {
  const [objective, ...others] = objectivesOf(files);
  if (!objective || others.length) throw new Error('The seed has no single Objective');
  return objective;
}
