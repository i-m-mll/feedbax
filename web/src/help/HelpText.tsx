import { helpShown, studioHelpText, useHelpShown, useStudioHelp, type HelpId } from './studioHelp';

/** A thing's help as a paragraph, while the Help setting is on and it has some. */
export function HelpText({ id }: { id: HelpId }) {
  useStudioHelp();
  useHelpShown();
  const text = helpShown() ? studioHelpText(id) : undefined;
  return text ? <p className="text-shell-muted">{text}</p> : null;
}
