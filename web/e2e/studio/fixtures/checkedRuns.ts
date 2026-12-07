import type { StudioPlanStepChecked, StudioSavedTrainRuns } from '../../../src/generated/studioContracts';
import { withStepChecked } from '../../../src/features/projectFolder/planSteps';

const waitMs = 120_000;

/**
 * The revision's `train-runs` reply once every step is checked: the reply, with each `plan_step_checked` event merged
 * by the page's rule until none is pending. Listens on the event connection before asking, so no step's event is
 * missed. `projectPath` is the project's `/api/projects/…` path and `origin` the Service's, the `baseURL` fixture.
 */
export async function checkedTrainRuns(origin: string, projectPath: string, revision: string): Promise<StudioSavedTrainRuns> {
  const project = decodeURIComponent(projectPath.split('/').pop()!);
  const signal = AbortSignal.timeout(waitMs);
  const connection = await fetch(`${origin}/api/events?${new URLSearchParams({ folder: project })}`, { signal });
  if (!connection.ok || !connection.body) throw new Error(`The event connection was refused: ${connection.status}`);
  const events = serverSentEvents(connection.body);
  try {
    await next(events, (kind) => kind === 'replay_complete');
    const reply = await fetch(`${origin}${projectPath}/train-runs?${new URLSearchParams({ revision })}`, { signal });
    if (!reply.ok) throw new Error(`train-runs answered ${reply.status}: ${await reply.text()}`);
    let runs = await reply.json() as StudioSavedTrainRuns;
    while (runs.pending?.length) {
      const event = await next(events, (kind, data) =>
        kind === 'plan_step_checked' && (data as StudioPlanStepChecked).project_id === project) as StudioPlanStepChecked;
      runs = withStepChecked(runs, event);
    }
    return runs;
  } finally {
    await events.return(undefined);
  }
}

async function next(events: AsyncGenerator<[string, unknown]>, wanted: (kind: string, data: unknown) => boolean) {
  for (;;) {
    const { value, done } = await events.next();
    if (done) throw new Error('The event connection closed before the event the test waits for.');
    if (wanted(...value)) return value[1];
  }
}

async function* serverSentEvents(body: ReadableStream<Uint8Array>): AsyncGenerator<[string, unknown]> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) return;
      buffer += decoder.decode(value, { stream: true });
      let end;
      while ((end = buffer.indexOf('\n\n')) >= 0) {
        const block = buffer.slice(0, end);
        buffer = buffer.slice(end + 2);
        let kind = 'message';
        const data: string[] = [];
        for (const line of block.split('\n')) {
          if (line.startsWith('event:')) kind = line.slice(6).trim();
          else if (line.startsWith('data:')) data.push(line.slice(5).trim());
        }
        if (data.length) yield [kind, JSON.parse(data.join('\n'))];
      }
    }
  } finally {
    await reader.cancel();
  }
}
