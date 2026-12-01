import { asApiRequestError, requestJson, sentBody } from '@/api/request';
import { parseContract, type StudioSceneGeometryRequest } from '@/generated/studioContracts';

export async function fetchProjectSceneGeometry(id: string, source: StudioSceneGeometryRequest, signal: AbortSignal) {
  const path = `/api/projects/${encodeURIComponent(id)}/scene/geometry`;
  try {
    const result = parseContract('StudioSceneGeometryResponse', await requestJson(path, {
      method: 'POST', body: sentBody('StudioSceneGeometryRequest', source, path), cache: 'no-store', signal,
    }));
    if (result.project_id !== id || result.revision !== source.revision || result.document_id !== source.document_id) {
      throw new Error('Scene response refers to a different authored model.');
    }
    const { drawn } = result;
    const { draw } = source;
    if (drawn.kind !== draw.kind && !(draw.kind === 'planned' && drawn.kind === 'unposed')) throw new Error('Scene response draws a different kind of pose from the request.');
    if (drawn.kind === 'recorded' && draw.kind === 'recorded' &&
      (drawn.frames.length !== draw.poses.length || !drawn.initial !== !draw.initial_pose)) {
      throw new Error('Scene response has different frames from the request.');
    }
    return result;
  } catch (error) {
    throw asApiRequestError(error, path);
  }
}
