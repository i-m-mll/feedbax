import { appTip } from '@window-shell/browser/tooltip';
import { studioName, type StudioNameId } from '@/components/activity/studioVocabulary';
import { helpAttributes } from './studioHelp';

/** A Studio name shown as a label, carrying its help. */
export function StudioName({ id }: { id: StudioNameId }) {
  return <span {...helpAttributes(id)}>{studioName(id)}</span>;
}

/** The tip of a glyph that stands for a name: the name and its help. */
export function studioTip(id: StudioNameId, placement?: 'bottom' | 'right') {
  return { ...appTip(studioName(id), placement), ...helpAttributes(id) };
}

/** A name's label and its help, for a control or an item that shows the label. */
export function studioLabel(id: StudioNameId) {
  return { label: studioName(id), help: id };
}
