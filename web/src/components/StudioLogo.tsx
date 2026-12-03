// The rich-gradient mark of web/public/icon.svg, one stop per 6.25% of each gradient, for each theme.
const GRADIENTS = {
  light: {
    ink: ['#494949', '#474747', '#414141', '#383838', '#2E2E2E', '#252525', '#1C1C1C', '#161616', '#141414', '#131313', '#111111', '#0E0E0E', '#0A0A0A', '#060606', '#030303', '#010101', '#000000'],
    accent: ['#38569F', '#37559E', '#36539D', '#344F9A', '#314A96', '#2D4492', '#293E8D', '#253787', '#213082', '#212C7D', '#212778', '#202373', '#20206F', '#201C6B', '#201A68', '#201967', '#201866'],
  },
  dark: {
    ink: ['#FFFFFF', '#FEFEFE', '#FBFCFD', '#F7F9FB', '#F2F6F9', '#EEF3F7', '#EAF0F5', '#E7EEF4', '#E6EDF3', '#E4EBF1', '#DDE5EC', '#D4DDE5', '#C9D3DE', '#BEC9D6', '#B5C1CF', '#AEBBCA', '#ACB9C8'],
    accent: ['#84AEFF', '#83ADFE', '#82ABFD', '#80A7FA', '#7DA2F6', '#799CF2', '#7596ED', '#718FE7', '#6D88E2', '#6D84DD', '#6D7FD8', '#6C7BD3', '#6C78CF', '#6C74CB', '#6C72C8', '#6C71C7', '#6C70C6'],
  },
};
const SPANS = { ink: [32, 706], accent: [251.66, 521.66] };

export function StudioLogo() {
  return (
    <svg viewBox="0 0 741 741" aria-hidden="true" strokeLinecap="round" strokeLinejoin="round">
      <defs>
        {Object.entries(GRADIENTS).flatMap(([theme, parts]) =>
          Object.entries(parts).map(([part, colors]) => {
            const [y1, y2] = SPANS[part as keyof typeof SPANS];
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
