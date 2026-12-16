import { asApiRequestError, requestJson, sentBody } from '@/api/request';
import {
  parseContract, type StudioAnalyzeRequest, type StudioAnalyzeValuesRequest,
} from '@/generated/studioContracts';

export async function readStudioAnalyze(projectId: string, body: StudioAnalyzeRequest, signal: AbortSignal) {
  const path = '/api/projects/' + encodeURIComponent(projectId) + '/authoring/analyze';
  try {
    const response = await requestJson(path, {
      method: 'POST', body: sentBody('StudioAnalyzeRequest', body, path), cache: 'no-store', signal,
    });
    const reviewed = parseContract('StudioAnalyzeAuthoring', response);
    if (reviewed.revision !== body.revision) throw new Error('Analyze revision changed');
    return reviewed;
  } catch (error) {
    throw asApiRequestError(error, path);
  }
}

/** The choices of a coordinate of a run's data, all of them or those in a range. */
export async function readAnalyzeValues(projectId: string, body: StudioAnalyzeValuesRequest, signal: AbortSignal) {
  const path = '/api/projects/' + encodeURIComponent(projectId) + '/authoring/analyze-values';
  try {
    const response = await requestJson(path, {
      method: 'POST', body: sentBody('StudioAnalyzeValuesRequest', body, path), cache: 'no-store', signal,
    });
    return parseContract('StudioAnalyzeValues', response).choices;
  } catch (error) {
    throw asApiRequestError(error, path);
  }
}
