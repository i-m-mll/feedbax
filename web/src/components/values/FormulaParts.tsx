import { useState } from 'react';
import type { StudioFieldFunction } from '@/generated/studioContracts';
import { studioName } from '@/components/activity/studioVocabulary';
import { callText, parameterLabel, rootFunctions, withFunction, type CallDraft, type FieldEdit, type FieldModel } from './fieldModel';
import { setPartDraft } from './partDrafts';
import { usePartMenu } from './partMenu';
import { ValueField } from './ValueField';
import { studioLabel } from '@/help/StudioName';

/**
 * A call's parts under its field: its function as a choice among `offered`, and each positional argument as a field.
 * Choosing a function keeps the arguments; an edit of a part writes the call's text once every argument is filled.
 */
export function CallParts({ model, call, offered, kind, menu }: {
  model: FieldModel; call: CallDraft; offered: readonly StudioFieldFunction[]; kind: 'formula' | 'shape';
  /** The function's list: told as it opens, and why it could not be read. */
  menu?: Pick<FieldModel, 'listOpen' | 'reason'>;
}) {
  const commit = model.commit;
  async function write(next: CallDraft) {
    const text = callText(model, next);
    if (!text || !commit) {
      setPartDraft(model.id, { kind, call: next });
      return undefined;
    }
    if (text === model.text) {
      setPartDraft(model.id, undefined);
      return undefined;
    }
    const failure = await commit({ kind: 'text', text });
    setPartDraft(model.id, failure ? { kind, call: next } : undefined);
    return failure;
  }
  const current = model.functions.find(({ id }) => id === call.function);
  if (!current) throw new Error(`The field offers no function ${call.function}`);
  const base = { names: model.names, functions: model.functions, kinds: [], kind: 'value' } as const;
  const parts: FieldModel[] = [
    {
      ...base, ...menu, id: model.id + '.function', ...studioLabel('function'), text: null, value: call.function,
      type: { kind: 'choice', options: offered.map(({ id, label }) => ({ value: id, label })) },
      commit: commit && ((edit: FieldEdit) => {
        const chosen = edit.kind === 'set' && offered.find(({ id }) => id === edit.value);
        return chosen && chosen.id !== call.function ? write(withFunction(call, chosen)) : Promise.resolve(undefined);
      }),
    },
    ...call.args.map((arg, index): FieldModel => ({
      ...base, id: `${model.id}.${index}`, label: parameterLabel(current, index), text: arg ?? '', type: { kind: 'string' },
      commit: commit && ((edit) => edit.kind === 'text'
        ? write({ ...call, args: call.args.map((value, at) => at === index ? edit.text : value) })
        : Promise.resolve(undefined)),
    })),
  ];
  return <div className="grid gap-1">
    {parts.map((part) => <ValueField key={part.id + JSON.stringify(part.value ?? part.text)} model={part} />)}
  </div>;
}

/** A Formula's parts: its outer function, chosen among those that fit at its root, and its arguments. */
export function FormulaParts({ model, call }: { model: FieldModel; call: CallDraft }) {
  const [open, setOpen] = useState(false);
  const menu = usePartMenu(model, [], open);
  return <CallParts model={model} call={call} offered={rootFunctions(model, call.function, menu)} kind="formula"
    menu={{ listOpen: setOpen, reason: menu.kind === 'failed' ? menu.reason : undefined }} />;
}
