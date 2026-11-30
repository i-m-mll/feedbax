import { useEffect, useLayoutEffect, useState } from 'react';
import { studioName } from '@/components/activity/studioVocabulary';
import { Button } from '@/components/ui/Button';
import { Dialog } from '@/components/ui/Dialog';
import { TextArea } from '@/components/ui/TextField';
import { shownError } from '@/api/shownErrors';
import vocabulary from '@/components/activity/vocabulary.json';
import { saveStudioHelp, studioHelpText, useHelpEditing, useStudioHelp, type HelpId } from './studioHelp';
import { StudioName } from '@/help/StudioName';

const interfaceHelp: Readonly<Record<string, string>> = vocabulary.help;

/** Outlines each thing with a help id and no help, while editing: one rule for all, and one exception per id that has help. */
function outlines(ids: Iterable<string>) {
  return [
    '[data-app-help] { outline: 1px dashed var(--studio-status-warning); outline-offset: 1px; }',
    ...[...ids].map((id) => `[data-app-help="${CSS.escape(id)}"] { outline: none; }`),
  ].join('\n');
}

/** While help is edited: a click on a thing with a help id opens its help in a box, and things with no help are outlined. */
export function HelpEditor() {
  const editing = useHelpEditing();
  const service = useStudioHelp();
  const [open, setOpen] = useState<{ id: HelpId; name: string }>();
  const [draft, setDraft] = useState('');
  const [reason, setReason] = useState<string>();
  useLayoutEffect(() => {
    if (!editing) return;
    const style = document.createElement('style');
    const pending = service.pending ?? {};
    const helped = new Set([...Object.keys(interfaceHelp), ...Object.keys(service.catalogue)]);
    for (const [id, text] of Object.entries(pending)) {
      if (text === null) helped.delete(id);
      else helped.add(id);
    }
    style.textContent = outlines(helped);
    document.head.append(style);
    return () => style.remove();
  }, [editing, service]);
  useEffect(() => {
    if (!editing) return;
    const click = (event: MouseEvent) => {
      const target = event.target instanceof Element ? event.target.closest<HTMLElement>('[data-app-help]') : null;
      if (!target?.dataset.appHelp || target.closest('[data-help-editor]')) return;
      event.preventDefault();
      event.stopPropagation();
      const id = target.dataset.appHelp as HelpId;
      setDraft(studioHelpText(id) ?? '');
      setReason(undefined);
      setOpen({ id, name: target.textContent?.trim() || target.dataset.appTip || '' });
    };
    document.addEventListener('click', click, { capture: true });
    return () => document.removeEventListener('click', click, { capture: true });
  }, [editing]);
  if (!open) return null;
  const close = () => setOpen(undefined);
  return <Dialog onClose={close} ariaLabel={studioName('editHelp')} manageFocus panelClassName="grid w-[min(28rem,90vw)] gap-2">
    <form data-help-editor="" className="grid gap-2" onSubmit={(event) => {
      event.preventDefault();
      void saveStudioHelp(open.id, draft).then(close, (error: unknown) => setReason(shownError(error)));
    }}>
      <div className="font-medium">{open.name}</div>
      <TextArea data-dialog-autofocus aria-label={studioName('help')} value={draft} invalid={!!reason}
        onChange={(event) => setDraft(event.currentTarget.value)}
        onKeyDown={(event) => {
          if (event.key === 'Enter' && !event.shiftKey) {
            event.preventDefault();
            event.currentTarget.form?.requestSubmit();
          }
        }} />
      {reason && <p role="status" className="text-shell-status-failure">{reason}</p>}
      <div className="flex justify-end gap-1">
        <Button variant="ghost" type="button" onClick={close}><StudioName id="cancel" /></Button>
        <Button type="submit"><StudioName id="save" /></Button>
      </div>
    </form>
  </Dialog>;
}
