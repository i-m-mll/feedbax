import ELK from 'elkjs/lib/elk-api.js';
import elkWorkerUrl from 'elkjs/lib/elk-worker.min.js?url';
import { mapPlacer } from './pipelineMapPlacement';

let worker: InstanceType<typeof ELK> | undefined;

/** The map's placement of a plan's cards, laid out in a worker off the interaction path. */
export const placePipelineMap = mapPlacer(() => worker ??= new ELK({ workerUrl: elkWorkerUrl }));
