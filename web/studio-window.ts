import { get, request as httpRequest } from 'node:http';
import type { Connect, Plugin } from 'vite';

type TicketState = { state: 'ready'; origin: string; ticket: string } | { state: 'refused'; fault: string } | { state: string };

/** Asks the Studio Service on `control` for a ticket for `body`, as the native client does, and returns its ready state. */
export function serviceTicket(control: string, body: object) {
  return new Promise<{ origin: string; ticket: string }>((resolve, reject) => {
    const call = httpRequest({
      socketPath: control, method: 'POST', path: '/_desktop/ticket', host: 'localhost',
      headers: { 'content-type': 'application/json' },
    }, (response) => {
      let text = '';
      response.setEncoding('utf8');
      response.on('data', (chunk: string) => { text += chunk; });
      response.on('error', reject);
      response.on('end', () => {
        const last = JSON.parse(text.trim().split('\n').at(-1) ?? 'null') as TicketState | null;
        if (last !== null && last.state === 'ready' && 'ticket' in last) resolve(last);
        else reject(new Error(`The Studio Service gave no ticket for ${JSON.stringify(body)}: ${text.trim()}`));
      });
    });
    call.on('error', reject);
    call.end(JSON.stringify(body));
  });
}

/** Whether `cookie` holds a session at the backend on `port`. */
function hasSession(port: string, cookie: string | undefined) {
  if (!cookie) return Promise.resolve(false);
  return new Promise<boolean>((resolve) => {
    const call = get({ host: '127.0.0.1', port, path: '/api/health', headers: { cookie } }, (response) => {
      response.resume();
      resolve(response.statusCode === 200);
    });
    call.on('error', () => resolve(false));
  });
}

/**
 * Under `scripts/dev.sh`, which names the Service's control socket and the window to open: a page load with no session
 * at the backend on `port` is sent to the backend's connect page with a new ticket, as the native client opens a window.
 */
export function studioWindow(control: string, window: object, port: string): Plugin {
  const connect: Connect.NextHandleFunction = (request, response, next) => {
    if (request.method !== 'GET' || request.url?.split('?')[0] !== '/') return next();
    hasSession(port, request.headers.cookie)
      .then(async (session) => {
        if (session) return next();
        const { ticket } = await serviceTicket(control, window);
        response.writeHead(302, { location: `/_desktop/connect#${ticket}`, 'cache-control': 'no-store' }).end();
      })
      .catch(next);
  };
  return {
    name: 'studio-window',
    apply: 'serve',
    configureServer(server) { server.middlewares.use(connect); },
    configurePreviewServer(server) { server.middlewares.use(connect); },
  };
}
