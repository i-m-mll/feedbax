import { ApiRequestError, call, operationPath } from '@/api/request';
import type { StudioAnalyzeRequest } from '@/generated/studioContracts';

export async function readStudioAnalyze(project: string, body: StudioAnalyzeRequest, signal: AbortSignal) {
  const reviewed = await call('readAnalyzeAuthoring', body, { project, signal });
  if (reviewed.revision !== body.revision) {
    throw new ApiRequestError('response', operationPath('readAnalyzeAuthoring', project), 'Analyze revision changed');
  }
  return reviewed;
}
