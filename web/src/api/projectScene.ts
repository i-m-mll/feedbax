import { ApiRequestError, call, operationPath } from '@/api/request';
import type { StudioSceneGeometryRequest } from '@/generated/studioContracts';

export async function fetchProjectSceneGeometry(project: string, source: StudioSceneGeometryRequest, signal: AbortSignal) {
  const result = await call('readSceneGeometry', source, { project, signal });
  const refused = (message: string) => new ApiRequestError('response', operationPath('readSceneGeometry', project), message);
  if (result.project_id !== project || result.revision !== source.revision || result.document_id !== source.document_id) {
    throw refused('Scene response refers to a different authored model.');
  }
  const { drawn } = result;
  const { draw } = source;
  if (drawn.kind !== draw.kind && !(draw.kind === 'planned' && drawn.kind === 'unposed')) throw refused('Scene response draws a different kind of pose from the request.');
  if (drawn.kind === 'recorded' && draw.kind === 'recorded' &&
    (drawn.frames.length !== draw.poses.length || !drawn.initial !== !draw.initial_pose)) {
    throw refused('Scene response has different frames from the request.');
  }
  return result;
}
