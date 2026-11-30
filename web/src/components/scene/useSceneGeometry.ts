import { useQueries } from '@tanstack/react-query';
import { useCallback } from 'react';
import { fetchProjectSceneGeometry } from '@/api/projectScene';
import type {
  ScenePlannedRequest, SceneRestRequest, StudioSceneGeometryFrame, StudioSceneGeometryRequest,
} from '@/generated/studioContracts';
import type { SceneModelGeometry, StateValues } from './trialScene';

/** The Model's geometry in one pose: being read, the answer, or why it could not be read. */
export type SceneGeometry =
  | { readonly kind: 'loading' }
  | { readonly kind: 'ready'; readonly geometry: SceneModelGeometry }
  | { readonly kind: 'failed'; readonly error: unknown; readonly retry: () => void };

/**
 * What the Scene poses the Model by: nothing, for the Model at rest; a trial not yet run, whose initial state the Service
 * builds, or else answers with the Model at rest and why it could not; or a result's recorded poses, one per frame, with its recorded initial pose when one was recorded.
 */
export type SceneDraw =
  | SceneRestRequest
  | ScenePlannedRequest
  | { readonly kind: 'recorded'; readonly result: string; readonly poses: readonly StateValues[]; readonly initial?: StateValues };

/** The Model at rest, as the Scene shows it with no trial and no result. */
export const atRest: SceneDraw = { kind: 'rest' };

/** The most poses one request asks for; a longer trial is read in windows of this many frames. */
const windowSize = 256;

function requests(source: Pick<StudioSceneGeometryRequest, 'revision' | 'document_id'>, draw: SceneDraw): StudioSceneGeometryRequest[] {
  if (draw.kind !== 'recorded') return [{ ...source, draw }];
  return Array.from({ length: Math.ceil(draw.poses.length / windowSize) }, (_, index) => ({
    ...source,
    draw: {
      kind: 'recorded', result: draw.result,
      poses: draw.poses.slice(index * windowSize, (index + 1) * windowSize).map((pose) => ({ ...pose })),
      ...index === 0 && draw.initial && { initial_pose: { ...draw.initial } },
    },
  }));
}

/**
 * The Model's geometry as `draw` poses it, read in as few requests as the window allows, so that a trial's playback
 * reads its frames once and then draws each from what was read. `at(index)` is the frame at that index (the one frame
 * of the Model at rest or of a planned trial); `initial()` is the recorded initial pose, when one was sent. Undefined
 * when there is no Model.
 */
export function useSceneGeometry(projectId: string, source: Pick<StudioSceneGeometryRequest, 'revision' | 'document_id'> | null,
  draw: SceneDraw) {
  const windows = source ? requests(source, draw) : [];
  const reads = useQueries({
    queries: windows.map((request) => ({
      queryKey: ['scene-geometry', projectId, request],
      queryFn: ({ signal }: { signal: AbortSignal }) => fetchProjectSceneGeometry(projectId, request, signal),
      staleTime: Infinity,
      refetchOnWindowFocus: false,
    })),
  });
  const read = useCallback((window: number, frameOf: (drawn: NonNullable<typeof reads[number]['data']>['drawn']) =>
    StudioSceneGeometryFrame | null | undefined): SceneGeometry | undefined => {
    const each = reads[window];
    if (!each) return undefined;
    if (each.error) return { kind: 'failed', error: each.error, retry: () => { void each.refetch(); } };
    if (!each.data) return { kind: 'loading' };
    const frame = frameOf(each.data.drawn);
    if (!frame) return undefined;
    const { document_id, drawn } = each.data;
    return { kind: 'ready', geometry: { document_id, elements: drawn.elements, frame, ...drawn.kind === 'unposed' && { cause: drawn.cause } } };
  }, [reads]);
  const at = useCallback((index: number) => read(Math.floor(index / windowSize), (drawn) =>
    drawn.kind === 'recorded' ? drawn.frames[index % windowSize] : drawn.frame), [read]);
  const initial = useCallback(() => read(0, (drawn) => drawn.kind === 'recorded' ? drawn.initial : undefined), [read]);
  return windows.length ? { at, initial } : undefined;
}
