import type { AnalysisDocument, Base, CompositeElement, Document, JsonValue, OperationElement } from '@/generated/studioContracts';
import { studioName } from '@/components/activity/studioVocabulary';
import { documentPayload, stepDocument } from './documentPayload';

type Documents = Readonly<Record<string, Document>> | null | undefined;
type Composed = Readonly<Record<string, JsonValue>> | undefined;
type Element = OperationElement | CompositeElement;

/** An Analysis payload's operations and figures by key. */
function payloadElements(payload: JsonValue | undefined): Readonly<Record<string, unknown>> {
  if (!payload || typeof payload !== 'object' || Array.isArray(payload)) return {};
  const section = (name: string) => {
    const members = payload[name];
    return members && typeof members === 'object' && !Array.isArray(members) ? members as Record<string, unknown> : {};
  };
  return { ...section('operations'), ...section('views') };
}

/** Whether element `value` of an Analysis is another Analysis placed as one card. */
export function isComposite(value: Element): value is CompositeElement {
  return 'base' in value;
}

/** The members of `operations` of one kind: the operations, or the composites. */
export function elementsOfKind<T extends Element>(
  operations: Readonly<Record<string, Element>>, kind: (value: Element) => value is T,
): Record<string, T> {
  return Object.fromEntries(Object.entries(operations).filter((entry): entry is [string, T] => kind(entry[1])));
}

export const isOperation = (value: Element): value is OperationElement => !isComposite(value);

/** What a placed composite reads and gives, and its type: the document it names, or Composite when it is inline. */
export function compositeInterior(composite: CompositeElement, documents: Documents, composed: Composed) {
  const base = composite.base;
  const named = 'document' in base && !base.unresolved && !base.pointer ? base.document : undefined;
  const payload = 'inline' in base ? base.inline
    : named ? documentPayload(documents, composed, named) as AnalysisDocument | undefined : undefined;
  return {
    inputs: Object.keys(payload?.inputs ?? {}),
    outputs: Object.keys(payload?.outputs ?? {}),
    type: named && documents?.[named] ? documents[named].label : studioName('composite'),
  };
}

/** The label of operation or figure `element` of the Analysis document step `step` of `project` reads. */
export function elementLabel(
  project: { readonly documents?: Documents; readonly steps?: Readonly<Record<string, { readonly base: Base }>> | null },
  composed: Composed, step: string, element: string,
) {
  const base = project.steps?.[step]?.base;
  const document = base && stepDocument(base);
  const member = document === undefined ? undefined : payloadElements(documentPayload(project.documents, composed, document))[element];
  if (member && typeof member === 'object' && 'base' in member && !('label' in member && member.label)) {
    return compositeInterior(member as CompositeElement, project.documents, composed).type;
  }
  const label = member && typeof member === 'object' && 'label' in member ? member.label : undefined;
  if (typeof label !== 'string') throw new Error(`Step ${step} reads no element ${element}.`);
  return label;
}
