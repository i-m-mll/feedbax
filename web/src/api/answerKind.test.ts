import { afterEach, expect, it, vi } from 'vitest';
import { answerKind, concernsProject, requestJson } from '@/api/request';

afterEach(() => vi.unstubAllGlobals());

// Catches a conflict shown on the gesture instead of reloading the project, and a service fault shown as the
// user's refusal: each failed answer is classified by its refusals' kinds, whatever its HTTP status.
it('classifies a failed answer by the kinds of its refusals, and a body without refusals as a defect', async () => {
  const revision = { code: 'revision_changed', current: 'a'.repeat(64), resource: 'project' };
  const answers = [
    Response.json({ refusals: [{ code: 'value_above_maximum', maximum: 3 }] }, { status: 422 }),
    Response.json({ refusals: [{ code: 'value_above_maximum', maximum: 3 }, revision] }, { status: 409 }),
    Response.json({ refusals: [revision, { code: 'project_file_unavailable' }] }, { status: 503 }),
    Response.json({ defect: '0badc0de' }, { status: 500 }),
    new Response('<html>Bad gateway</html>', { status: 502 }),
  ];
  vi.stubGlobal('fetch', vi.fn(async () => answers.shift()!));

  const kinds = [];
  const concerning = [];
  for (let attempt = 0; attempt < 5; attempt++) {
    const error = await requestJson('/api/thing', { signal: new AbortController().signal }).catch((failure: unknown) => failure);
    kinds.push(answerKind(error));
    concerning.push(concernsProject(error));
  }

  expect(kinds).toEqual(['refused', 'conflict', 'unavailable', 'defect', 'defect']);
  expect(concerning).toEqual([false, true, true, true, true]);
});
