import logo from '@/assets/studioLogo.json';

/** The rich-gradient mark of web/public/icon.svg, its gradients for each theme drawn from `logo`. */
export function StudioLogo() {
  return (
    <svg viewBox="0 0 741 741" aria-hidden="true" strokeLinecap="round" strokeLinejoin="round">
      <defs>
        {Object.entries(logo.gradients).flatMap(([theme, parts]) =>
          Object.entries(parts).map(([part, colors]) => {
            const [y1, y2] = logo.spans[part as keyof typeof logo.spans];
            return (
              <linearGradient key={`${theme}-${part}`} id={`studio-logo-${part}-${theme}`} gradientUnits="userSpaceOnUse" x1={0} x2={0} y1={y1} y2={y2}>
                {colors.map((color, i) => <stop key={i} offset={i / (colors.length - 1)} stopColor={color} />)}
              </linearGradient>
            );
          }),
        )}
      </defs>
      <g style={{ fill: 'var(--studio-logo-accent)' }}>
        <path d="M458.351,251.66L278.351,386.66L458.351,521.66L458.351,251.66Z" />
        <path d="M349.902,392.66L278.351,392.66C275.04,392.66 272.351,389.971 272.351,386.66C272.351,383.348 275.04,380.66 278.351,380.66L349.831,380.66L349.902,392.66Z" />
        <path d="M402.188,476.558L402.391,296.559L628.665,296.813L628.463,476.813L402.188,476.558Z" />
      </g>
      <g style={{ stroke: 'var(--studio-logo-ink)', fill: 'var(--studio-logo-paper)' }}>
        <path d="M193.54,616.352L194.079,184.827L583.536,122.367" fill="none" strokeWidth={180} />
        <rect x="111.328" y="498.532" width="172.803" height="172.803" strokeWidth={70} />
        <circle cx="201.232" cy="192.521" r="93.985" strokeWidth={70} />
      </g>
    </svg>
  );
}
