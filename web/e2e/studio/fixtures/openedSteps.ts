import type { Page } from '@playwright/test';

/** One request of the page, at epoch seconds: `answered` or `abandoned` once the page has read or given it up. */
export type Asked = {
  id: number; method: string; path: string; route: string; step: string; asked: number; answered?: number; abandoned?: number;
};
declare global { interface Window { openedSteps: { step: string; asked: Asked[]; refused: string[] } } }

/**
 * Names each request the page makes while `openedSteps.step` is set, and follows it to its answer or its end. With
 * `readOnly`, from the page's start, the page writes nothing and starts no run: every request but a read is answered
 * with nothing and listed in `refused`, and its checks of the statuses ask for no automatic run.
 */
export function followRequests(readOnly: boolean) {
  const reads = /^\/api\/(execution\/task-trials\/sample|jobs\/warm|projects\/[^/]+\/(authoring\/.+|scene\/geometry|model\/(connections|projection|attachment-defaults|fields|evaluate-model)|files\/read|members\/name|run-details|result-keeping\/(held|planned-outputs|outputs)|figures\/mean|evaluate-(replay|objective)))$/;
  const state = window.openedSteps = { step: '', asked: [] as Asked[], refused: [] as string[] };
  performance.setResourceTimingBufferSize(1_000_000);
  const send = window.fetch;
  const now = () => (performance.timeOrigin + performance.now()) / 1000;
  window.fetch = async (input, init) => {
    const url = new URL(input instanceof Request ? input.url : input, location.href);
    const method = (init?.method ?? (input instanceof Request ? input.method : 'GET')).toUpperCase();
    if (readOnly && url.pathname.startsWith('/api/')) {
      if (method !== 'GET' && !reads.test(url.pathname)) {
        state.refused.push(`${method} ${url.pathname}`);
        return new Response(null, { status: 204 });
      }
      if (url.pathname.endsWith('/train-runs')) url.searchParams.set('automatic', 'false');
    }
    if (!state.step || !url.pathname.startsWith('/api/')) return send(input, init);
    const route = url.pathname.replace(/^\/api\/(projects\/[^/]+\/)?/, '').replace(/^(authoring\/train)\/[^/]+/, '$1/*');
    const asked: Asked = { id: state.asked.length, method, path: url.pathname, route, step: state.step, asked: now() };
    state.asked.push(asked);
    const headers = new Headers(init?.headers ?? (input instanceof Request ? input.headers : undefined));
    headers.set('x-profile-request', String(asked.id));
    try {
      const response = await send(input instanceof Request ? input : url, { ...init, headers });
      // Until its body is read, which the page does not do of every answer.
      asked.answered = now();
      const text = response.text.bind(response);
      const read = async () => {
        try {
          const body = await text();
          asked.answered = now();
          return body;
        } catch (error) {
          asked.answered = undefined;
          asked.abandoned = now();
          throw error;
        }
      };
      response.text = read;
      response.json = async () => JSON.parse(await read());
      return response;
    } catch (error) {
      asked.abandoned = now();
      throw error;
    }
  };
}

const view: Record<string, string> = { analyze: 'analysis', train: 'model', evaluate: 'model', synthesize: 'model' };

/** Opens the step `id` of the map, and the view of its `kind` whose reads take longest. */
export async function openStep(page: Page, id: string, kind: string) {
  await page.evaluate(([step, command]) => {
    const head = document.querySelector<HTMLElement>(`[data-map-step="${step}"] button[data-canvas-focus]`)!;
    window.openedSteps.step = step;
    head.click();
    if (command) requestAnimationFrame(() => requestAnimationFrame(() =>
      document.querySelector<HTMLElement>(`[role=tab][data-command-id="${command}"], button[data-command-id="${command}"]`)?.click()));
  }, [id, view[kind]] as const);
}
