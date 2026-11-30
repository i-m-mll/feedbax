import { installSettings } from '@window-shell/browser/settings';
import { useId, useLayoutEffect, useRef, type ReactNode } from 'react';
import { helpAttributes, type HelpId } from '@/help/studioHelp';

/** A label and its control; the search field matches on the label and `search`. */
export function SettingRow({ label, help, search, children }: { label: string; help?: HelpId; search?: string; children: ReactNode }) {
  return (
    <div className="shell-settings__row" data-settings-search-text={search}>
      <span aria-hidden="true" className="shell-settings__row-label" {...helpAttributes(help)}>{label}</span>
      <div className="shell-settings__row-control">{children}</div>
    </div>
  );
}

export interface SettingsSection {
  readonly id: string;
  readonly title: string;
  readonly help?: HelpId;
  readonly rows: ReactNode;
}

/** A settings page on window-shell's layout: the section list with its search field, and the sections. */
export function SettingsPage({ label, searchLabel, sections }: {
  label: string; searchLabel: string; sections: readonly SettingsSection[];
}) {
  const root = useRef<HTMLDivElement>(null);
  const id = useId();
  useLayoutEffect(() => installSettings(root.current!).dispose, []);
  return (
    <div ref={root} className="shell-settings">
      <div className="shell-settings__layout">
        <nav className="shell-settings__nav" aria-label={label}>
          <input type="search" className="shell-settings__search" aria-label={searchLabel}
            placeholder={searchLabel} />
          {sections.map((section) => (
            <button key={section.id} type="button" className="shell-settings__link" aria-controls={`${id}-${section.id}`}
              {...helpAttributes(section.help)}>
              {section.title}
            </button>
          ))}
        </nav>
        <div className="shell-settings__content">
          {sections.map((section) => (
            <section key={section.id} id={`${id}-${section.id}`} className="shell-settings__section"
              aria-labelledby={`${id}-${section.id}-title`}>
              <h3 id={`${id}-${section.id}-title`} className="shell-settings__section-title" {...helpAttributes(section.help)}>{section.title}</h3>
              {section.rows}
            </section>
          ))}
        </div>
      </div>
    </div>
  );
}
