import type {
  StudioJobSnapshot, StudioPlanCheckFailed, StudioPlanStepChecked, StudioSavedTrainRuns,
} from '../../../src/generated/studioContracts';
import { checkedStep, failedCheck, joinedReply, PlanParts, withStepChecked } from '../../../src/features/projectFolder/planParts';

const waitMs = 120_000;

/**
 * The revision's `train-runs` reply once every step holds an outcome read after the request: the reply, with each
 * `plan_step_checked` or `plan_check_failed` event merged by the page's rule until no step is pending or holds an
 * outcome of a check before `started_check`. The event connection opens at the cursor of a read made before asking,
 * so no step's event is missed. `projectPath` is the project's `/api/projects/…` path and `origin` the Service's, the `baseURL` fixture.
 */
export async function checkedTrainRuns(origin: string, projectPath: string, revision: string): Promise<StudioSavedTrainRuns> {
  const project = decodeURIComponent(projectPath.split('/').pop()!);
  const signal = AbortSignal.timeout(waitMs);
  // The stream opens at the cursor of a read, as a window's does.
  const read = await fetch(`${origin}/api/jobs?${new URLSearchParams({ project })}`, { signal });
  if (!read.ok) throw new Error(`The jobs read was refused: ${read.status}`);
  const { cursor } = await read.json() as StudioJobSnapshot;
  const after = `${cursor.instance}:${cursor.position}`;
  const connection = await fetch(`${origin}/api/events?${new URLSearchParams({ folder: project, after })}`, { signal });
  if (!connection.ok || !connection.body) throw new Error(`The event connection was refused: ${connection.status}`);
  const events = serverSentEvents(connection.body);
  try {
    const parts = new PlanParts<StudioSavedTrainRuns>();
    const ask = async (start: boolean) => {
      const reply = await fetch(`${origin}${projectPath}/train-runs?${new URLSearchParams({ revision, start: String(start) })}`, { signal });
      if (!reply.ok) throw new TrainRunsRefused(reply.status, await reply.text());
      return parts.read(await reply.json() as StudioSavedTrainRuns, new Map());
    };
    let runs = await ask(true);
    // A step's outcome numbered below the check the request started was read before the request arrived.
    const started = runs.reply.started_check!;
    const waiting = ({ pending, step_checks, failed }: StudioSavedTrainRuns) =>
      pending?.length || [...step_checks ?? [], ...failed ?? []].some(({ check }) => check < started);
    while (waiting(runs.reply)) {
      const [kind, event] = await next(events, (kind, data) =>
        (kind === 'plan_step_checked' || kind === 'plan_check_failed') && (data as StudioPlanStepChecked).project_id === project);
      if (kind === 'plan_check_failed') runs = failedCheck(event as StudioPlanCheckFailed).reduce(withStepChecked, runs);
      else {
        // An event that completes a part this read does not hold, such as another revision's, is read again as a reply.
        const check = checkedStep(parts, event as StudioPlanStepChecked);
        runs = check ? withStepChecked(runs, check) : await ask(false);
      }
    }
    return joinedReply(runs);
  } finally {
    await events.return(undefined);
  }
}

/** `train-runs` refused the read, with the status and body of its reply. */
export class TrainRunsRefused extends Error {
  constructor(readonly status: number, readonly body: string) {
    super(`train-runs answered ${status}: ${body}`);
  }
}

async function next(events: AsyncGenerator<[string, unknown]>, wanted: (kind: string, data: unknown) => boolean) {
  for (;;) {
    const { value, done } = await events.next();
    if (done) throw new Error('The event connection closed before the event the test waits for.');
    if (wanted(...value)) return value;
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
