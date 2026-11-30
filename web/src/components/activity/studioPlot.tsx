type Point = [number, number];

export const plotWidth = 240;
export const plotHeight = 126;
const plotInset = 8;

const concise = new Intl.NumberFormat(undefined, { maximumSignificantDigits: 4 });
const scientific = new Intl.NumberFormat(undefined, { notation: 'scientific', maximumSignificantDigits: 4 });

function needsScientific(value: number) {
  const magnitude = Math.abs(value);
  return magnitude > 0 && (magnitude < 0.001 || magnitude >= 10_000);
}

export function formatMetric(value: number) {
  return (needsScientific(value) ? scientific : concise).format(value);
}

/** The one format of an axis's tick values: scientific for all of them when any needs it. */
export function metricTickFormat(values: readonly number[]) {
  const format = values.some(needsScientific) ? scientific : concise;
  return (value: number) => format.format(value);
}

export function projectSeries(series: readonly Point[][], preserveAspect = false) {
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const track of series) {
    for (const [x, y] of track) {
      minX = Math.min(minX, x);
      maxX = Math.max(maxX, x);
      minY = Math.min(minY, y);
      maxY = Math.max(maxY, y);
    }
  }
  if (!Number.isFinite(minX)) return series;
  const width = plotWidth - 2 * plotInset;
  const height = plotHeight - 2 * plotInset;
  const spanX = maxX - minX;
  const spanY = maxY - minY;
  let scaleX = spanX > 0 ? width / spanX : Infinity;
  let scaleY = spanY > 0 ? height / spanY : Infinity;
  if (preserveAspect) scaleX = scaleY = Math.min(scaleX, scaleY);
  if (!Number.isFinite(scaleX)) scaleX = 1;
  if (!Number.isFinite(scaleY)) scaleY = 1;
  return series.map((track) => track.map(([x, y]): Point => [
    plotWidth / 2 + (x - minX - spanX / 2) * scaleX,
    plotHeight / 2 - (y - minY - spanY / 2) * scaleY,
  ]));
}

/** The radius of the largest mark a track draws, its last point; nothing it draws reaches further from its points. */
export const trackMarkRadius = 3;

export function PlotTrack({ points, dashed, className = 'text-shell-foreground' }: {
  points: Point[]; dashed?: boolean; className?: string;
}) {
  const last = points[points.length - 1];
  if (!last) return null;
  return (
    <g className={className}>
      <polyline
        points={points.map(([x, y]) => `${x},${y}`).join(' ')}
        fill="none"
        stroke="currentColor"
        strokeWidth={2}
        strokeDasharray={dashed ? '4 3' : undefined}
        strokeLinejoin="round"
        vectorEffect="non-scaling-stroke"
      />
      <circle cx={last[0]} cy={last[1]} r={trackMarkRadius} fill="currentColor" />
    </g>
  );
}
