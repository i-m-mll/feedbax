import { serviceDidNotRespond, serviceResponded } from './connection';
import { refusalText } from '@/components/activity/studioVocabulary';
import {
  ContractViolation, operations, parseContract, refusalContracts, refusalTexts, type ContractName, type ContractTypeMap,
  type OperationEntry, type OperationId, type Place, type Refusal, type RefusalKind,
} from '@/generated/studioContracts';

/**
 * `request`: Studio's own check refused what it was about to send, so nothing was sent. `response`: the service's
 * answer did not satisfy its contract.
 */
export type ApiRequestErrorKind = 'network' | 'http' | 'request' | 'response';

export class ApiRequestError extends Error {
  readonly kind: ApiRequestErrorKind;
  readonly status: number | null;
  readonly path: string;
  /** Why the service refused the request, when it answered with refusals. */
  readonly refusals: readonly Refusal[];
  /** The ref under which the service logged its own defect, when it answered with one. */
  readonly defect: string | undefined;
  readonly method: string | undefined;
  /** The body sent, or refused before sending. */
  readonly sent: unknown;

  constructor(
    kind: ApiRequestErrorKind,
    path: string,
    message: string,
    options: {
      status?: number | null; cause?: unknown; refusals?: readonly Refusal[]; defect?: string;
      method?: string; sent?: unknown;
    } = {},
  ) {
    super(message);
    this.name = 'ApiRequestError';
    this.kind = kind;
    this.status = options.status ?? null;
    this.path = path;
    this.refusals = options.refusals ?? [];
    this.defect = options.defect;
    this.method = options.method;
    this.sent = options.sent;
    (this as Error & { cause?: unknown }).cause = options.cause;
  }

  /** The contract violation behind a `request` or `response` error. */
  get violation(): ContractViolation | undefined {
    const { cause } = this as Error & { cause?: unknown };
    return cause instanceof ContractViolation ? cause : undefined;
  }
}

/** The JSON body of a request, once it satisfies `contract`; a body that does not is Studio's defect and is not sent. */
export function sentBody<K extends ContractName>(contract: K, body: ContractTypeMap[K], path: string, method = 'POST') {
  return checkedBody(contract, body, path, method);
}

function checkedBody(contract: ContractName, body: unknown, path: string, method: string) {
  try {
    parseContract(contract, body);
  } catch (error) {
    throw new ApiRequestError('request', path, error instanceof Error ? error.message : String(error), {
      cause: error, method, sent: body,
    });
  }
  return JSON.stringify(body);
}

interface ErrorBody {
  readonly refusals?: readonly Refusal[];
  readonly defect?: string;
}

/** What a failed response's body says: its refusals, each checked against its code's contract, or a defect's ref. */
async function parseErrorBody(response: Response): Promise<ErrorBody> {
  let body: unknown;
  try {
    body = await response.json();
  } catch {
    return {};
  }
  if (!body || typeof body !== 'object') return {};
  if ('refusals' in body && Array.isArray(body.refusals)) return { refusals: body.refusals.map(parseRefusal) };
  if ('defect' in body && typeof body.defect === 'string') return { defect: body.defect };
  return {};
}

function parseRefusal(item: unknown): Refusal {
  const code = item && typeof item === 'object' && 'code' in item ? item.code : undefined;
  if (typeof code !== 'string' || !(code in refusalContracts)) {
    throw new Error(`The service refused with an unknown code ${JSON.stringify(code)}`);
  }
  return parseContract(refusalContracts[code as Refusal['code']], item) as Refusal;
}

/** What a refusal's text names: a place by its run's step, and never a key. A caller that knows the project's labels formats the
 * refusal itself with `refusalText`. */
function placeLabel(named: Place | string) {
  return typeof named === 'string' ? '' : named.step ?? '';
}

/** What `refusals` say together, each in its declared text. */
export const refusalMessage = (refusals: readonly Refusal[]) => refusals.map((refusal) => refusalText(refusal, placeLabel)).join(' ');

/** The error of a failed response: its refusals, as their text says them, or its defect's ref. */
export async function failedResponse(path: string, response: Response, method: string | undefined): Promise<ApiRequestError> {
  let body: ErrorBody;
  try {
    body = await parseErrorBody(response);
  } catch (error) {
    return new ApiRequestError('response', path, error instanceof Error ? error.message : String(error), {
      cause: error, status: response.status, method,
    });
  }
  const refused = body.refusals && refusalMessage(body.refusals);
  return new ApiRequestError('http', path, refused || `Request failed with status ${response.status}`, {
    status: response.status, ...body, method,
  });
}

/**
 * A request that changes nothing, whatever its method. `signal` aborts it when nothing on the page shows what it reads
 * any more, which closes its connection: that is how the service learns to drop it.
 */
export interface ReadOptions extends RequestInit {
  readonly signal: AbortSignal;
}

/** A request that changes something, which runs to its end whatever the page then shows. */
export interface WriteOptions extends RequestInit {
  readonly method: 'POST' | 'PUT' | 'PATCH' | 'DELETE';
  readonly writes: true;
  readonly signal?: never;
}

export type RequestOptions = ReadOptions | WriteOptions;

/** What makes a POST a read or a write. */
export type Posted = Pick<ReadOptions, 'signal'> | Pick<WriteOptions, 'writes'>;

/** The service's response to a request. */
export async function requestResponse(path: string, options: RequestOptions): Promise<Response> {
  let response: Response;
  const headers = new Headers(options.headers);
  if (!headers.has('Content-Type')) headers.set('Content-Type', 'application/json');
  try {
    response = await fetch(path, {
      ...options,
      headers,
    });
  } catch (error) {
    if (options.signal?.aborted) throw error;
    serviceDidNotRespond();
    throw new ApiRequestError('network', path, 'Service unreachable', { cause: error, method: options.method });
  }
  serviceResponded();

  if (!response.ok) throw await failedResponse(path, response, options.method);

  return response;
}

/** Sends a request whose answer the caller does not read; its body is read anyway, since a response served `no-store`
 * whose body is never read never finishes loading. */
export async function requestDone(path: string, options: RequestOptions): Promise<void> {
  await (await requestResponse(path, options)).arrayBuffer();
}

export async function requestJson(path: string, options: RequestOptions): Promise<unknown> {
  const response = await requestResponse(path, options);
  return response.json() as Promise<unknown>;
}

type Operation<Id extends OperationId> = (typeof operations)[Id];
export type OperationRequest<Id extends OperationId> = ContractTypeMap[Operation<Id>['request']];
export type OperationResponse<Id extends OperationId> = ContractTypeMap[Operation<Id>['response']];
type OperationAnswer<Id extends OperationId> = Extract<Refusal, { code: Operation<Id>['answers'][number] }>;

/** A refusal the caller of an operation branches on, returned in place of its response. */
export class Answered<R extends Refusal = Refusal> {
  constructor(readonly refusal: R) {}

  /** The error thrown for this answer by a caller that has no use for it. */
  failure(path: string) {
    return new ApiRequestError('http', path, refusalMessage([this.refusal]), { status: 422, refusals: [this.refusal] });
  }
}

type AnsweredBy<R> = R extends Refusal ? Answered<R> : never;

/** What an operation returns: its response, or one of its answers. */
export type Called<Id extends OperationId> = OperationResponse<Id> | AnsweredBy<OperationAnswer<Id>>;

/** A project's operation names its project; a read is dropped by `signal` once nothing shows what it reads. */
export type CallOptions<Id extends OperationId> =
  (Operation<Id>['project'] extends true ? { readonly project: string } : { readonly project?: never }) &
  (Operation<Id>['writes'] extends true ? { readonly signal?: never } : { readonly signal: AbortSignal });

/** Where operation `id` is asked, of `project` when it is a project's. */
export function operationPath(id: OperationId, project?: string) {
  return project === undefined ? `/api/op/${id}` : `/api/projects/${encodeURIComponent(project)}/op/${id}`;
}

/**
 * Asks the service for operation `id`. The request is checked before it is sent, the response is parsed, and a
 * refusal among the operation's answers is returned as `Answered`; any other failure is thrown as an `ApiRequestError`.
 */
export function call<Id extends OperationId>(id: Id, request: OperationRequest<Id>, options: CallOptions<Id>): Promise<Called<Id>>;
export function call(
  id: OperationId, request: unknown, options: { readonly project?: string; readonly signal?: AbortSignal },
): Promise<unknown> {
  return asked(id, request, options, parseContract);
}

/**
 * `call` for an operation whose response holds authored documents: the response is checked against its contract and
 * returned as received, since a parsed copy fills defaults the author did not write and drops own keys such as
 * `__proto__`.
 */
export function callReceived<Id extends OperationId>(id: Id, request: OperationRequest<Id>, options: CallOptions<Id>): Promise<Called<Id>>;
export function callReceived(
  id: OperationId, request: unknown, options: { readonly project?: string; readonly signal?: AbortSignal },
): Promise<unknown> {
  return asked(id, request, options, (contract, response) => {
    parseContract(contract, response);
    return response;
  });
}

async function asked(
  id: OperationId, request: unknown, options: { readonly project?: string; readonly signal?: AbortSignal },
  read: (contract: ContractName, response: unknown) => unknown,
): Promise<unknown> {
  const operation: OperationEntry = operations[id];
  const path = operationPath(id, options.project);
  try {
    const body = checkedBody(operation.request, request, path, 'POST');
    const sent: RequestOptions = options.signal
      ? { method: 'POST', body, cache: 'no-store', signal: options.signal }
      : { method: 'POST', writes: true, body };
    return read(operation.response, await requestJson(path, sent));
  } catch (error) {
    const answer = error instanceof ApiRequestError
      ? error.refusals.find((refusal) => operation.answers.includes(refusal.code)) : undefined;
    if (answer) return new Answered(answer);
    throw asApiRequestError(error, path);
  }
}

/** A failure reading the service's answer at `path`: the error itself when the request failed, else a `response` error. */
export function asApiRequestError(error: unknown, path: string): ApiRequestError {
  if (error instanceof ApiRequestError) return error;
  return new ApiRequestError('response', path, error instanceof Error ? error.message : String(error), { cause: error });
}

/** The request got no response: the window's connection reports it, not the region that asked. */
export function isUnanswered(error: unknown): error is ApiRequestError {
  return error instanceof ApiRequestError && error.kind === 'network';
}

const answerOrder: readonly RefusalKind[] = ['unavailable', 'conflict', 'refused'];

/**
 * How the service answered a failed request: the kind of its refusals (the most severe, when there are several), or
 * `defect` when it answered with a defect's ref or in no form this page reads. Undefined for an error that is not an
 * answer.
 */
export function answerKind(error: unknown): RefusalKind | 'defect' | undefined {
  if (!(error instanceof ApiRequestError) || error.kind !== 'http') return undefined;
  return answerOrder.find((kind) => error.refusals.some((refusal) => refusalTexts[refusal.code].kind === kind)) ?? 'defect';
}

/** The service did not answer, or failed answering: a fault of the connection or the service, not of the request. */
export function isServiceFailure(error: unknown): error is ApiRequestError {
  const kind = answerKind(error);
  return isUnanswered(error) || kind === 'unavailable' || kind === 'defect';
}

/** A failure that concerns the whole project, not the gesture that met it: the service failed, or the project changed
 * outside the gesture. */
export function concernsProject(error: unknown): boolean {
  return isServiceFailure(error) || answerKind(error) === 'conflict';
}
