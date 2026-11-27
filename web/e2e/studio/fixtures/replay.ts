import type { APIResponse, Response } from '@playwright/test';
import { composedDrawn, type TrialReplay } from '../../../src/api/jobs';
import type { StudioTrialReplayResponse } from '../../../src/generated/studioContracts';

/** A replay reply as Studio reads it, its trial records composed from the shared and per-trial leaves. */
export async function replayOf(response: Response | APIResponse): Promise<TrialReplay> {
  const reply = await response.json() as StudioTrialReplayResponse;
  return { ...reply, drawn: composedDrawn(reply.drawn) };
}
