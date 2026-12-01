import { Sigma } from 'lucide-react';
import { useId } from 'react';
import { studioName } from '@/components/activity/studioVocabulary';
import { FieldRow } from '@/components/ui/FieldRow';
import { ReferenceField, type ReferenceChoice, type ReferenceGroup } from '@/components/values/ReferenceField';
import { outputName } from '@/features/pipeline/planView';
import type { ElementSelectionStore } from '@/features/projectWindow/elementSelection';
import type {
  AnalysisDocument, InputBinding, InputRole, OperationDataset, SourceVerdict, StepInput, StudioAnalyzeDeclare,
} from '@/generated/studioContracts';
import type { AuthoredProject } from './authoredEdits';
import { documentBinding } from './InputEditor';
import type { ShownDocuments } from './memberLabels';
import {
  chosenDocument, documentChoice, documentGroup, documentKind, stepChoice, stepChoiceId, stepGroup,
} from './referenceChoices';
import type { PlanStepView } from '@/features/pipeline/planView';
import { studioLabel } from '@/help/StudioName';

type Declaration = NonNullable<AnalysisDocument['inputs']>[string];
type Source = StepInput | OperationDataset;
export type RoleKind = Declaration['kind'];

/** An operation's output in another Analyze card, shown as `card · operation · product`. */
export interface CardOutput {
  readonly step: string;
  readonly element: string;
  readonly product: string;
  readonly name: string;
}

export const outputChoiceId = ({ step, element, product }: Pick<CardOutput, 'step' | 'element' | 'product'>) =>
  JSON.stringify(['output', step, element, product]);

export function outputChoice(output: CardOutput): ReferenceChoice {
  return { id: outputChoiceId(output), label: output.name, glyph: <Sigma /> };
}

type Readable = Exclude<RoleKind, 'dataset'>;
type Read = StudioAnalyzeDeclare['binding'];

/** The steps and documents a Model or Task role can read, and what each of the step's declared inputs reads. */
export interface RoleReaders {
  groups(kind: Readable): readonly ReferenceGroup[];
  /** The binding of a choice of `groups`. */
  binding(choice: ReferenceChoice): Read | undefined;
  /** The choice the step binds the declared input `input` to. */
  read(input: string): ReferenceChoice | undefined;
}

/** What the Model and Task roles of step `self`'s operations can read, by the inputs the catalog declares for them. */
export function roleReaders({ roles, self, steps, project, documents, inputs }: {
  roles: Readonly<Record<string, InputRole>>;
  self: string;
  steps: readonly PlanStepView[];
  project: AuthoredProject;
  documents: ShownDocuments;
  /** The step's bindings of its declared inputs. */
  inputs: Readonly<Record<string, InputBinding | null | undefined>>;
}): RoleReaders {
  const producers = (role: InputRole) =>
    steps.filter(({ id, kind }) => id !== self && role.producers.some((entry) => entry.kind === kind));
  const kinds = [...new Set(Object.values(roles).flatMap(({ documents: read }) => read))];
  return {
    groups: (kind) => {
      const role = roles[kind];
      if (!role) throw new Error(`The catalog declares no Analyze ${kind} input.`);
      return [
        ...role.producers.length ? [stepGroup(producers(role))] : [],
        ...role.documents.length ? [documentGroup(project, role.documents)] : [],
      ];
    },
    binding: (choice) => {
      const document = chosenDocument(choice);
      const role = document !== undefined && documentKind(project, document, kinds);
      if (role) return documentBinding(role, document);
      const step = steps.find(({ id }) => stepChoiceId(id) === choice.id);
      return step && { step: step.id };
    },
    read: (input) => {
      const binding = inputs[input];
      if (!binding || Array.isArray(binding)) return undefined;
      if ('source' in binding && 'document' in binding.source) {
        const role = documentKind(project, binding.source.document, kinds);
        return role && documentChoice(documents, role, binding.source.document);
      }
      if (!('step' in binding) || binding.element != null) return undefined;
      const step = steps.find(({ id }) => id === binding.step);
      return step && stepChoice(step);
    },
  };
}

export const sourceId = (source: Source) => JSON.stringify('input' in source ? [source.input] : [source.element, source.product]);

/**
 * An operation's or figure's input roles. A dataset role is wired to one of the document's inputs or another
 * operation's output; a Model or Task role to one of the steps or documents that fit it, which declares an input
 * reading it. Picking fills a role from an element on the canvas.
 */
export function AnalyzeElementInputs({ document, element, roles, inputs, declarations, inputName, outputs, sources: fitting, readers, picking, refusal,
  onWire, onDeclare }: {
  document: string;
  element: string;
  roles: readonly { name: string; label: string; kind: RoleKind }[];
  /** Each role's sources with the Service's verdict on each: a dataset role offers only those that fit. */
  sources: Readonly<Record<string, readonly SourceVerdict[]>>;
  inputs: Readonly<Record<string, Source>>;
  declarations: Readonly<Record<string, Declaration>>;
  /** A declared input's name, by what the step binds it to. */
  inputName: (input: string) => string;
  /** Each other operation's shown name and dataset products. */
  outputs: readonly { element: string; name: string; products: readonly { product: string; label: string }[] }[];
  readers?: RoleReaders;
  picking: ElementSelectionStore;
  /** Why a role's last wiring was refused. */
  refusal?: (role: string) => string | undefined;
  onWire?: (role: string, source: Source) => void;
  onDeclare?: (role: string, binding: Read) => void;
}) {
  const labelId = useId();
  const named = (id: string) => ({ kind: 'element', address: { document, element: { kind: 'named', id } } }) as const;
  const wiredOutput = ({ element: source, product }: OperationDataset) => {
    const shown = outputs.find((output) => output.element === source);
    return outputName(shown?.name ?? source, shown?.products.find((item) => item.product === product)?.label ?? product);
  };
  return <>{roles.map(({ name, label, kind }) => {
    const fits = new Set((fitting[name] ?? []).filter(({ refused }) => !refused).map(({ source }) => sourceId(source)));
    const offered = (choice: ReferenceChoice) => kind !== 'dataset' || fits.has(choice.id);
    const read = (input: string) => kind === 'dataset' ? undefined : readers?.read(input);
    const documentInputs = Object.entries(declarations).filter(([input, declaration]) => declaration.kind === kind && !read(input))
      .map(([input]): ReferenceChoice => ({ id: sourceId({ input }), label: inputName(input), pick: named(input) })).filter(offered);
    const products = kind !== 'dataset' ? [] : outputs.filter((output) => output.element !== element)
      .flatMap(({ element: source, name: shown, products }) => products
        .map(({ product, label: productLabel }): ReferenceChoice => ({ id: sourceId({ element: source, product }), label: outputName(shown, productLabel) }))
        .filter(offered).map((choice, index) => index === 0 ? { ...choice, pick: named(source) } : choice));
    const readable = kind === 'dataset' ? [] : readers?.groups(kind) ?? [];
    const choices = new Map([...documentInputs, ...products].map((choice) => [choice.id, choice]));
    const wired = inputs[name];
    const sources = new Map<string, Source>([
      ...Object.keys(declarations).map((input): [string, Source] => [sourceId({ input }), { input }]),
      ...outputs.flatMap(({ element: source, products }) =>
        products.map(({ product }): [string, Source] => [sourceId({ element: source, product }), { element: source, product }])),
    ]);
    const refused = refusal?.(name);
    return <FieldRow key={name} label={label} labelId={`${labelId}-${name}`}>
      <ReferenceField label={label} aria-labelledby={`${labelId}-${name}`} picking={picking} problem={refused}
        groups={[
          ...documentInputs.length || kind === 'dataset' ? [{ ...studioLabel('inputs'), choices: documentInputs }] : [],
          ...kind === 'dataset' ? [{ ...studioLabel('operations'), choices: products }] : readable,
        ]}
        value={wired ? ('input' in wired && read(wired.input)) || choices.get(sourceId(wired)) || { id: sourceId(wired), label: 'input' in wired ? inputName(wired.input)
          : wiredOutput(wired) } : null}
        onChoose={onWire && ((choice) => {
          const source = sources.get(choice.id);
          if (source) return onWire(name, source);
          const binding = readers?.binding(choice);
          if (binding) onDeclare?.(name, binding);
        })} />
    </FieldRow>;
  })}</>;
}
